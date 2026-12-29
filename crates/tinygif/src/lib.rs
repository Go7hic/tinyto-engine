//! A Rust GIF encoder with exact playback preservation and perceptual quality targets.
//!
//! [`Fidelity::Exact`] preserves displayed pixels and timing. [`Fidelity::Judged`] searches
//! palette and LZW candidates against a caller-provided [`Judge`]. The optional `judge` feature
//! supplies [`Fidelity::perceptual`] with SSIMULACRA2; `parallel` schedules independent work
//! with Rayon. The search returns the smallest passing output it finds, not a global optimum.
//!
//! ```no_run
//! use tinygif::{Animation, DecodeLimits, Fidelity, Options};
//!
//! let source = Animation::decode(&std::fs::read("in.gif")?, DecodeLimits::default())?;
//! let exact = tinygif::encode(&source, &Options::new(Fidelity::Exact))?;
//! std::fs::write("out.gif", &exact.bytes)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod analysis;
mod animation;
mod clock;
mod cycle;
mod decode;
mod disposal;
mod exact;
#[cfg(feature = "judge")]
mod judge;
mod lzw;
mod palette;
mod percept;
mod plan;
#[cfg(feature = "judge")]
#[doc(hidden)]
pub mod ruler;
mod screen;
mod search;
mod source;
mod temporal;
mod verify;
mod write;

use std::fmt;

pub use animation::{
    Animation, AnimationBuilder, Block, BlockKind, DecodeLimits, PlayedDelay, Px, Repeat,
};
#[cfg(feature = "judge")]
pub use judge::Ssimulacra2Judge;

/// Encode `source` as the smallest GIF that meets `options.fidelity` within `options.max_bytes`.
///
/// Guarantees whatever the fidelity: canvas, repeat and every frame's played delay are kept;
/// the transparency mask of every displayed moment equals the source's; only `options.blocks`
/// are written. The final bytes are LZW-decoded through `gif` 0.14 and compared with the source
/// at every moment before returning (mismatch gives `Error::Internal`, never bad output).
///
/// `Fidelity::Exact` produces no output larger than `max_bytes`: if the smallest identical GIF
/// is over the cap the result is `NotReached` with `best: None` and
/// `smallest_passing_over_cap` holding its size (it passes, being exact, but does not fit).
pub fn encode(source: &Animation, options: &Options<'_>) -> Result<Outcome, Error> {
    for block in &options.blocks {
        if block.kind == BlockKind::PlainText {
            return Err(Error::Unsupported(Unsupported::PlainTextBlock));
        }
        if !write::is_extension_block(&block.bytes) {
            return Err(Error::Input("block is not one extension block"));
        }
        // A block the reader would not take back as a block (a loop extension, an unknown
        // label) cannot be carried: the output check compares what the reader finds.
        if !matches!(
            decode::classify_extension(&block.bytes),
            decode::Classified::Kept(_)
        ) {
            return Err(Error::Input(
                "block is a loop extension or has an unknown label",
            ));
        }
    }
    if options.stop.is_some_and(|stop| stop.should_stop()) {
        return Err(Error::Stopped);
    }
    match options.fidelity {
        Fidelity::Exact => {}
        Fidelity::Judged(judge) => return search::run(source, options, judge, None),
        #[cfg(feature = "judge")]
        Fidelity::Perceptual { target } => {
            let judge = Ssimulacra2Judge::new(source, target).map_err(Error::Judge)?;
            return search::run(source, options, &judge, Some(target));
        }
    }

    let settings = exact::Settings::new(options.compat, options.stop);
    let bytes =
        exact::encode(source, &options.blocks, &settings).map_err(|failure| match failure {
            exact::Failure::Stopped => Error::Stopped,
            exact::Failure::Unrepresentable { frame, colours } => {
                Error::Unrepresentable { frame, colours }
            }
            exact::Failure::Internal(what) => Error::Internal(what),
        })?;
    verify::check(&bytes, source, &options.blocks).map_err(Error::Internal)?;

    if options.max_bytes.is_some_and(|cap| bytes.len() > cap) {
        return Err(Error::NotReached {
            best: None,
            smallest_passing_over_cap: Some(bytes.len()),
        });
    }
    Ok(Outcome {
        bytes,
        mode: ModeUsed::Exact,
        verdict: None,
        encodes: 1,
        judged: 0,
        stopped_early: false,
    })
}

/// What the allocator and the process keep beyond the terms above (the dictionary, the planner's
/// per-frame tallies, process overhead): fitted so that no measured peak of the
/// corpus (peak resident size of `examples/exact_report`) exceeds the estimate.
const SLACK_BYTES: u64 = 16 << 20;

/// Peak bytes for one `encode` of this shape, including the caller's `Animation` (composed
/// frames and the source structure) and `shape.input_bytes`. Core terms only: the lossy layer
/// adds its analysis and per-probe terms when it exists.
///
/// The terms: composed frames (4 B per pixel), the source structure (up to 1 B per pixel),
/// a cyclic exposure bit per canvas pixel, the caller's input and retained source packets,
/// and the canvas-sized working state
/// of one encode (screen and its copies, the target and cells of the parse, the checker's
/// decode: 44 B per pixel). The built-in judge scores online; its source replay and candidate
/// canvases fit this allowance without retaining eight sample pictures or a second animation.
/// The built-in judge may additionally retain up to 64 MiB of source feature planes. An opt-in judge floor cache adds
/// 8 MiB through `Judge::extra_memory_bytes`.
/// Custom judges report additional retained state with `Judge::extra_memory_bytes`.
/// Also counted: up to three 1 MiB
/// retained real frame prices, a fixed 16 MiB of slack (allocator and process overhead),
/// one bounded direct Exact dictionary cache, and three output-sized buffers while a completed
/// plan competes with source replay and its wire frames.
pub fn memory_estimate(shape: &Shape, options: &Options<'_>) -> u64 {
    let pixels = u64::from(shape.width) * u64::from(shape.height);
    let frames = u64::from(shape.frames);
    let animation = frames * pixels * 4 + frames * pixels + pixels.div_ceil(64) * 8;
    let working = pixels * 44
        + SLACK_BYTES
        + (3 << 20)
        + lzw::Trie::EXTRA_BYTES
        + exact::table::SHARING_EXTRA_BYTES;
    let output = options
        .max_bytes
        .map_or(shape.input_bytes, |cap| cap as u64);
    let core = animation + 2 * shape.input_bytes + working + 3 * output;
    let judge_extra = match options.fidelity {
        Fidelity::Exact => 0,
        Fidelity::Judged(judge) => judge.extra_memory_bytes(),
        #[cfg(feature = "judge")]
        Fidelity::Perceptual { .. } => judge::SOURCE_CACHE_BYTES,
    };
    match options.fidelity {
        Fidelity::Exact => core,
        _ => core + lossy_extra(pixels, frames, output, options.effort) + judge_extra,
    }
}

/// What the lossy layer adds to the core terms: the analysis (a colour id of 4 bytes, a weight
/// of 1 byte and a motion flag of 1 byte per pixel; the colour book and palette mapping at 60 bytes per distinct colour, at most 2^20 of
/// them) and four ordinary tasks in flight (the Exact encode runs beside the three probes of a round): each a
/// screen, classes, errors and the parse's planes, 56 bytes per canvas pixel, and its output.
/// A rejection-only external judge may also materialize composed preview frames alongside
/// each mapped palette candidate. On small noise-dominated animations the temporal candidate
/// additionally holds stable flags and a second analysis while its mapped source is encoded.
/// A large local-table trial can run four parses beside each other inside each of three probes.
fn lossy_extra(pixels: u64, frames: u64, output: u64, effort: Effort) -> u64 {
    // The large-canvas paired-palette run peaked about 25 MiB above the plane-only estimate.
    // Leave additional room for allocator retention, temporary per-cut bookkeeping and the
    // frame-adaptive search's at-most-1-MiB cache of already checked probes. After
    // analysis is dropped, final repair may hold two compact animations (at most
    // 100,000 frame pixels each, 800,000 pixel bytes together) beside the source.
    // Nearby quality probes rebuild only that compact analysis, never alongside
    // the ordinary search's analysis, and use at most three of the reserved tasks.
    const LOSSY_SLACK_BYTES: u64 = 48 << 20;
    // Keep the conservative 4-MiB dictionary allowance per probe even though row
    // generations now allow 16-bit entries in the direct 4096-code by 256-symbol table.
    const RD_DICTIONARIES: u64 = 3 * (4 << 20);
    // A four-way local-table trial can own three extra dictionaries per probe, plus each
    // rectangle's ids, classes, weights, errors, symbols and diffusion plane. Count a
    // whole-canvas class copy as well. Three probes may be coding at once.
    let extra_trials = if cfg!(feature = "parallel") && pixels > 40_000 {
        let workers = if pixels <= plan::FOUR_TRIAL_CANVAS as u64 {
            9
        } else {
            3
        };
        workers * ((4 << 20) + 2 * pixels + 26 * pixels.min(150_000))
    } else {
        0
    };
    // A compact clip can run two whole global-table encodes per probe. The second
    // encode owns its own dictionary, screen planes and output in each of three probes.
    let extra_cuts = if cfg!(feature = "parallel") && pixels <= 40_000 && frames * pixels <= 100_000
    {
        3 * ((4 << 20) + pixels * 56 + output)
    } else {
        0
    };
    let analysis = frames * pixels * 6 + (frames * pixels).min(1 << 20) * 60;
    // A large canvas or long medium canvas may code two stable-palette candidates side by side. Count both mapped
    // animations even though the main lambda probes have already finished by then.
    let mapped_bytes = frames.saturating_mul(pixels).saturating_mul(4);
    let mapped = if cfg!(feature = "parallel")
        && (pixels >= 500_000 || (pixels > 40_000 && frames >= 16))
        && mapped_bytes <= 128 << 20
    {
        2 * frames * pixels * 4
    } else {
        frames * pixels * 4
    };
    let temporal = if frames * pixels <= 2_000_000 {
        frames * pixels * 7
    } else {
        0
    };
    // Cap-bound, medium grayscale and long indexed clips may map stable palettes beside RD.
    // Include each mapped animation, canvas work, output and Exact planner scratch.
    let cap_workers = if cfg!(feature = "parallel") && frames * pixels <= 500_000 {
        search::palette_batch_width(pixels, frames as usize) as u64
    } else {
        0
    };
    let rescue_workers = cap_workers.max(search::parallel_palette_workspaces(pixels, frames));
    let parallel_rescue = rescue_workers * (frames * pixels * 4 + pixels * 56 + output + (4 << 20));
    // Long indexed animations may encode one unjudged inner-gap probe beside
    // the usual three. Its parser and local-table trials have separate storage.
    let deferred_probe = if cfg!(feature = "parallel")
        && effort != Effort::Fast
        && search::indexed_palette_shape(pixels, frames)
    {
        let trials = if pixels <= plan::FOUR_TRIAL_CANVAS as u64 {
            3
        } else {
            1
        };
        (4 << 20)
            + pixels * 56
            + plan::trial_buffer_storage(pixels)
            + output
            + 5 * lzw::rd_parse::DISTANCE_BYTES
            + trials * ((4 << 20) + 2 * pixels + 26 * pixels.min(150_000))
    } else {
        0
    };
    let disposal = if effort != Effort::Fast && frames > 1 {
        disposal::workspace_count(pixels, frames) * disposal::workspace_bytes(pixels)
    } else {
        0
    };
    // Each ordinary probe owns one fixed-plane Exact reparser. Compact paired cuts and
    // an indexed deferred probe add their own reparsers. Mapped candidates and finalized
    // disposal repairs each retain a separate Exact dictionary. Local RD table trials
    // use the RD dictionary, not an additional Exact reparser.
    let cut_reparsers =
        if cfg!(feature = "parallel") && pixels <= 40_000 && frames * pixels <= 100_000 {
            3
        } else {
            0
        };
    let repair_reparsers = if disposal == 0 {
        0
    } else {
        disposal::workspace_count(pixels, frames)
    };
    // A fixed-plane reparse can retain its greedy codes while a bounded lazy
    // candidate grows another code vector. Exact frame pricing already held
    // two competing parses; reserve this extra vector for each reparser here.
    let exact_caches =
        (3 + cut_reparsers + u64::from(deferred_probe != 0) + rescue_workers + repair_reparsers)
            * (lzw::Trie::EXTRA_BYTES + 4 * pixels + 512);
    // Each ordinary probe may retain its current packed frame while trying a
    // narrower alphabet; compact cuts and a deferred probe have their own copy.
    let narrow_trials = (3 + cut_reparsers + u64::from(deferred_probe != 0)) * output;
    LOSSY_SLACK_BYTES
        + exact_caches
        + narrow_trials
        + plan::band_merge_storage(pixels, frames, effort)
        + disposal
        + if effort == Effort::Fast {
            3 * plan::fast_trial_storage(pixels)
        } else {
            0
        }
        + RD_DICTIONARIES
        + 3 * plan::trial_buffer_storage(pixels)
        // Up to three probes, each with its main parser and four local-table trials.
        + 15 * lzw::rd_parse::DISTANCE_BYTES
        + palette::GRAY_FIT_BYTES
        + extra_trials
        + extra_cuts
        + analysis
        + mapped
        + mapped
        + temporal
        + parallel_rescue
        + deferred_probe
        + 4 * (pixels * 56 + output)
}

/// The size of an input, for `memory_estimate`.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub width: u16,
    pub height: u16,
    pub frames: u32,
    pub input_bytes: u64,
}

/// What the output must preserve. More variants arrive with the lossy layer, so match with a
/// wildcard.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum Fidelity<'j> {
    /// RGBA-identical playback, smallest such GIF. Total for decoded GIFs; builder input may
    /// return `Unrepresentable`.
    Exact,
    /// Smallest output the judge passes. An Exact encode is produced first as the anytime
    /// candidate and wins if it is smaller.
    Judged(&'j dyn Judge),
    /// Smallest output the built-in judge ([`Ssimulacra2Judge`]) scores at `target` or more
    /// (see `Fidelity::perceptual`).
    #[cfg(feature = "judge")]
    Perceptual { target: f64 },
}

impl Fidelity<'static> {
    /// The built-in judge: SSIMULACRA2 0.5.1 on 8 frames at playback-time midpoints, transparent
    /// pixels scored over black and over white keeping the lower, the worst frame allowed 10
    /// under `target`, and floors of 20 dB PSNR and 16 dB on the worst 8x8 window over every
    /// frame. The judge is built from the source when `encode` runs.
    #[cfg(feature = "judge")]
    pub fn perceptual(target: f64) -> Fidelity<'static> {
        Fidelity::Perceptual { target }
    }
}

impl fmt::Debug for dyn Judge + '_ {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("dyn Judge")
    }
}

/// A deterministic judge that holds its own reference to the source. Encoded bytes alone decide
/// acceptance; a judge may optionally reject an exact animation before it is coded.
pub trait Judge: Sync {
    fn assess(&self, bytes: &[u8]) -> Result<Verdict, JudgeError>;

    /// Extra retained state beyond the standard canvas-sized scoring workspace.
    /// Return a conservative upper bound; memory estimates include this allowance.
    fn extra_memory_bytes(&self) -> u64 {
        0
    }

    /// Whether `frames_below` can provide complete feedback for source frames. Judges using the
    /// default implementation avoid paying for a lower-lambda probe that they cannot guide.
    fn supports_frame_feedback(&self) -> bool {
        false
    }

    /// Optional diagnostic for a frame-adaptive candidate. Return the zero-based source-frame
    /// indices whose displayed score is below `minimum` or whose frame breaks a gate floor, or
    /// `None` when the played timelines cannot be aligned. Merged holds may cover several
    /// source frames; any failing overlap, including steady repeated playback, names that
    /// source frame. `only = None` scores every frame; `Some` scores exactly those source
    /// frames, after checking the whole timeline's alignment. Compact search may repair or
    /// reject a sampled pass using complete feedback. A passing `assess` is still required.
    fn frames_below(
        &self,
        _bytes: &[u8],
        _minimum: f64,
        _only: Option<&[usize]>,
    ) -> Result<Option<Vec<usize>>, JudgeError> {
        Ok(None)
    }

    /// Optional rejection-only preview for an animation that Exact would encode pixel-for-pixel.
    /// Return true only when those displayed frames and timings are certain to fail `assess`.
    /// Returning false means either passing or unknown; the actual file is still encoded and
    /// judged. A false rejection discards a possible smaller candidate, so judges should leave
    /// this at its default unless they can evaluate the same gate on the composed frames.
    fn rejects_exact_preview(&self, _animation: &Animation) -> bool {
        false
    }

    /// Optional rejection-only check of the first displayed frame of an Exact candidate.
    /// Return true only for a failure that cannot be changed by later frames or their timings.
    /// Returning false lets the encoder build the full candidate and run the normal checks.
    fn rejects_exact_first_frame(&self, _canvas: (u16, u16), _pixels: &[Px]) -> bool {
        false
    }

    /// Optional target for choosing the first probes. It does not change the assessment
    /// thresholds. An external judge without a known target may
    /// leave this as `None` and retains the generic first-round placement.
    fn target_hint(&self) -> Option<f64> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// Passes iff `mean >= target` and `worst >= target - worst_allowance`.
    Scored {
        mean: f64,
        worst: f64,
        target: f64,
        worst_allowance: f64,
    },
    /// A structural floor failed (PSNR, SSIM, the worst 8x8 block, or the frame structure).
    /// Treated as "too lossy" and never used to fit the search's score model.
    Fail(FloorFailure),
}

impl Verdict {
    pub fn passes(&self) -> bool {
        match *self {
            Verdict::Scored {
                mean,
                worst,
                target,
                worst_allowance,
            } => mean >= target && worst >= target - worst_allowance,
            Verdict::Fail(_) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorFailure {
    Psnr,
    Ssim,
    WorstBlock,
    Structure,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JudgeError(pub String);

impl fmt::Display for JudgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "judge failed: {}", self.0)
    }
}

impl std::error::Error for JudgeError {}

pub struct Options<'a> {
    fidelity: Fidelity<'a>,
    compat: Compat,
    effort: Effort,
    max_bytes: Option<usize>,
    blocks: Vec<Block>,
    stop: Option<&'a dyn Stop>,
    memory_limit: Option<u64>,
    lossy_only: bool,
}

impl<'a> Options<'a> {
    pub fn new(fidelity: Fidelity<'a>) -> Self {
        Options {
            fidelity,
            compat: Compat::Default,
            effort: Effort::Normal,
            max_bytes: None,
            blocks: Vec::new(),
            stop: None,
            memory_limit: None,
            lossy_only: false,
        }
    }

    pub fn compat(mut self, compat: Compat) -> Self {
        self.compat = compat;
        self
    }

    /// Bounds work; Exact has no search to bound yet, so it is stored for the lossy layer.
    pub fn effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Outputs above this never win. Callers that want "smaller than the input" pass input - 1.
    pub fn max_bytes(mut self, bytes: usize) -> Self {
        self.max_bytes = Some(bytes);
        self
    }

    /// Written after the loop extension, in order. The caller's metadata policy is this list.
    /// Plain text blocks are refused (`Unsupported::PlainTextBlock`): they belong to a frame,
    /// and the writer cannot keep them next to it.
    pub fn blocks(mut self, blocks: Vec<Block>) -> Self {
        self.blocks = blocks;
        self
    }

    pub fn stop(mut self, stop: &'a dyn Stop) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Above this the lossy layer streams its analysis. Exact keeps no analysis, so it is
    /// stored for later.
    pub fn memory_limit(mut self, bytes: u64) -> Self {
        self.memory_limit = Some(bytes);
        self
    }

    /// A judged encode codes only the lossy candidates: the caller codes the Exact GIF itself
    /// (with `Fidelity::Exact`, beside this one) and keeps the smaller. Without it a judged
    /// encode also codes Exact and returns it where it is the smaller. No effect on Exact.
    pub fn lossy_only(mut self, lossy_only: bool) -> Self {
        self.lossy_only = lossy_only;
        self
    }

    #[allow(dead_code)]
    pub(crate) fn effort_level(&self) -> Effort {
        self.effort
    }

    #[allow(dead_code)]
    pub(crate) fn memory_cap(&self) -> Option<u64> {
        self.memory_limit
    }
}

/// Decoder-compatibility tier. `Conservative` never emits Previous disposal (and never leaves
/// a full LZW dictionary without a clear code).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compat {
    #[default]
    Default,
    Conservative,
}

/// Bounds work only. Never changes what passing means.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    Fast,
    #[default]
    Normal,
    Max,
}

/// Cooperative cancellation, polled once per frame.
pub trait Stop: Sync {
    fn should_stop(&self) -> bool;
}

#[non_exhaustive]
#[derive(Clone, PartialEq)]
pub struct Outcome {
    pub bytes: Vec<u8>,
    pub mode: ModeUsed,
    /// The judge's verdict on `bytes`; None for Exact.
    pub verdict: Option<Verdict>,
    pub encodes: u32,
    pub judged: u32,
    /// Cancelled after a candidate existed: `bytes` is the best so far.
    pub stopped_early: bool,
}

impl fmt::Debug for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Outcome")
            .field("bytes", &format_args!("{} bytes", self.bytes.len()))
            .field("mode", &self.mode)
            .field("verdict", &self.verdict)
            .field("encodes", &self.encodes)
            .field("judged", &self.judged)
            .field("stopped_early", &self.stopped_early)
            .finish()
    }
}

#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeUsed {
    Exact,
    /// The rate-distortion search, including palette-size candidates, at a judged point.
    Rd,
}

#[non_exhaustive]
#[derive(Debug)]
pub enum Error {
    Decode(DecodeError),
    /// Builder input only: frame `frame` needs `colours` (> 256) opaque colours after
    /// transparency and frames cannot be split. Also returned for a decoded animation under
    /// `Compat::Conservative` when a frame has to be stored as the source stored it and the
    /// source stored it with Previous disposal.
    Unrepresentable {
        frame: u32,
        colours: u32,
    },
    /// No output both passed and fit `max_bytes`. For Exact: `best` is `None` and
    /// `smallest_passing_over_cap` is the size of the identical GIF that did not fit.
    NotReached {
        best: Option<Box<Outcome>>,
        smallest_passing_over_cap: Option<usize>,
    },
    /// Cancelled before any candidate existed.
    Stopped,
    Unsupported(Unsupported),
    Judge(JudgeError),
    /// The caller's input is not usable (a frame of the wrong size, a malformed block).
    Input(&'static str),
    /// Final-bytes self check failed. A bug, reported instead of returning bad output.
    Internal(&'static str),
}

#[derive(Debug)]
pub enum DecodeError {
    Malformed(&'static str),
    Truncated,
    LimitExceeded { what: &'static str },
}

#[derive(Debug)]
pub enum Unsupported {
    PlainTextBlock,
    PartialAlphaWithoutCutoff,
    /// Decoders disagree on loop settings after image data; keep the original file.
    LoopExtensionAfterImage,
    /// A lossy fidelity this build cannot produce yet.
    Lossy,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Malformed(what) => write!(f, "malformed GIF: {what}"),
            DecodeError::Truncated => f.write_str("truncated GIF"),
            DecodeError::LimitExceeded { what } => write!(f, "GIF exceeds the {what} limit"),
        }
    }
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Unsupported::PlainTextBlock => "plain text extension blocks cannot be carried",
            Unsupported::PartialAlphaWithoutCutoff => {
                "partial alpha needs an alpha cutoff to become a GIF mask"
            }
            Unsupported::LoopExtensionAfterImage => {
                "a loop extension after image data cannot be normalized across decoders"
            }
            Unsupported::Lossy => {
                "lossy encoding is unavailable for this animation or compatibility tier"
            }
        })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(error) => error.fmt(f),
            Error::Unrepresentable { frame, colours } => {
                write!(
                    f,
                    "frame {frame} needs {colours} colours, a GIF frame holds 256"
                )
            }
            Error::NotReached {
                smallest_passing_over_cap,
                ..
            } => match smallest_passing_over_cap {
                Some(size) => write!(
                    f,
                    "the smallest passing output ({size} bytes) is over the cap"
                ),
                None => f.write_str("no output fits the cap"),
            },
            Error::Stopped => f.write_str("stopped"),
            Error::Unsupported(what) => what.fmt(f),
            Error::Judge(error) => error.fmt(f),
            Error::Input(what) => write!(f, "unusable input: {what}"),
            Error::Internal(what) => write!(f, "internal error: {what}"),
        }
    }
}

impl std::error::Error for DecodeError {}
impl std::error::Error for Unsupported {}
impl std::error::Error for Error {}

/// For benchmark harnesses and calibration: one lossy encode at a fixed λ, no judge. The bytes
/// are the same on every platform for the same input, options and index.
pub mod tooling {
    use crate::analysis::Analysis;
    use crate::palette::{PaletteTree, Prepared};
    use crate::plan::{self, Failure, Job, LambdaIndex};
    use crate::{verify, Animation, Block, Compat, Effort, Error, Fidelity, Options};

    /// The analysis of one source, ready to encode at any λ index.
    pub struct Session<'a> {
        source: &'a Animation,
        analysis: Analysis,
        tree: PaletteTree,
        prepared: Prepared,
        blocks: Vec<Block>,
        compat: Compat,
        effort: Effort,
    }

    impl<'a> Session<'a> {
        /// `None` when the source has no opaque pixel (nothing to code lossily).
        pub fn new(source: &'a Animation, options: &Options<'_>) -> Option<Session<'a>> {
            let analysis = Analysis::for_effort(source, options.effort);
            let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
            let mut prepared = Prepared::new(&analysis, &tree, plan::search_for(options.effort).k)?;
            if options.effort == Effort::Fast {
                let target = match &options.fidelity {
                    Fidelity::Judged(judge) => judge.target_hint(),
                    #[cfg(feature = "judge")]
                    Fidelity::Perceptual { target } => Some(*target),
                    Fidelity::Exact => None,
                };
                if target.is_some_and(|target| target <= 75.0) {
                    prepared.guard_exact_rgb(&analysis);
                }
            }
            Some(Session {
                source,
                analysis,
                tree,
                prepared,
                blocks: options.blocks.clone(),
                compat: options.compat,
                effort: options.effort,
            })
        }

        /// The GIF at λ = 2^((index - 64) / 16), index 0..=160.
        pub fn encode_at(&self, lambda_index: u16) -> Result<Vec<u8>, Error> {
            let job = Job {
                selected_error: false,
                source: self.source,
                analysis: &self.analysis,
                tree: Some(&self.tree),
                prepared: &self.prepared,
                blocks: &self.blocks,
                compat: self.compat,
                effort: self.effort,
                stop: None,
            };
            let mut encoded = plan::encode(&job, LambdaIndex::clamped(i32::from(lambda_index)))
                .map_err(|failure| match failure {
                    Failure::Stopped => Error::Stopped,
                    Failure::Internal(what) => Error::Internal(what),
                })?;
            verify::check_lossy(&encoded.bytes, self.source, &self.blocks, &encoded.moments)
                .map_err(Error::Internal)?;
            if !crate::cycle::finish_probe(&job, &mut encoded).map_err(|failure| match failure {
                Failure::Stopped => Error::Stopped,
                Failure::Internal(what) => Error::Internal(what),
            })? {
                return Err(Error::Unsupported(crate::Unsupported::Lossy));
            }
            Ok(encoded.bytes)
        }
    }

    /// λ at a grid index.
    pub fn lambda(index: u16) -> f32 {
        LambdaIndex(index).value()
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod testutil;
