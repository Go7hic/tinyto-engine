//! The λ search: the smallest output a judge passes.
//!
//! λ lives on the integer grid of `plan::LambdaIndex`; every probe is one encode at a grid index
//! followed by one judge call. The probes of a round are fixed by the results of the rounds
//! before it, never by the number of threads, so two runs with the same judge give the same
//! answer on one thread or many. The Exact encode runs beside the whole search, not before it:
//! it is only compared with the winner at the end.
//!
//! What a search is looking for is the lowest index that passes. Two things bound it. The score
//! of the judge rises with the index, about half a point to the index, with noise of about a
//! half point, so where the score decides, the answer is known to a couple of indices from a
//! line through the scores. And a floor of the judge (a block of the picture wrong by too much)
//! fails everything under some index that the scores do not predict, so where a floor decides,
//! only probes tell, and the search narrows a bracket of a pass and a fail by thirds.
//!
//! | Round | Probes |
//! |---|---|
//! | 1 | three: 12 under the prior index, 32 under it (a floor or an easy picture shows there) and 8 over it (a hard picture shows there) |
//! | 2 or more | two or three, from the pass and the fail nearest each other (the bracket) and the scores: where a line through the scores reaches the passing line plus a margin, and the index either side of it; thirds of the bracket when the fail has no score; see `next_round` |
//!
//! A bracket is done when its indices are adjacent, or when the bytes between its fail and its
//! pass are under a share of the pass (`BRACKET_TOLERANCE`: nothing in it can save more; from
//! the fourth round `LATE_BRACKET_TOLERANCE`, as a round that late costs as much as the first).
//! `Verdict::Fail` means "too lossy" at that index and is never used to fit the scores.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use crate::analysis::Analysis;
use crate::animation::{Animation, Px};
use crate::palette::{PaletteTree, Prepared};
use crate::plan::{self, Failure, Job, LambdaIndex};
use crate::{
    exact, temporal, verify, write, Error, Judge, ModeUsed, Options, Outcome, Stop, Verdict,
};

/// Margin over the passing line that the fitted index aims for.
const AIM_MARGIN: f64 = 0.2;
/// Score points per index step when nothing better is known (measured: 0.2 on a flat picture
/// held back by a floor, 0.65 on a photographic one).
const DEFAULT_SLOPE: f64 = 0.45;
/// Rounds in all; the search gives up after the last.
const MAX_ROUNDS: usize = 6;
/// Probes in the first round, around the prior. Replayed on the swept curves of the comparison
/// corpus, this round and the late tolerance below waited 16% less and spent 18% fewer CPU
/// seconds than a round of -28, 0 and 11 with 1% throughout, for slightly fewer bytes: lower
/// indices code faster, and most pictures pass under the photographs' prior.
const FIRST_ROUND: [i32; 3] = [-32, -12, 8];
/// At medium and high targets, quiet animations often pass well below the photographic prior.
/// Put the first parallel probes below it so the search does not pay for a high-quality encode
/// it cannot use. At low targets the original prior is already close to the passing region.
const QUIET_FIRST_ROUND: [i32; 3] = [-56, -32, -12];
/// How far over the high-target prior to place the upper scout of a long animation.
/// It is an absolute lambda index, not an offset from whichever prior the API entry uses.
const LONG_HIGH_SCOUT_MARGIN: i32 = 11;

fn first_round_offsets(quiet: bool, target_hint: Option<f64>) -> [i32; 3] {
    if quiet && target_hint.is_some_and(|target| target >= 72.0) {
        QUIET_FIRST_ROUND
    } else {
        FIRST_ROUND
    }
}

/// A medium-complexity animation can use the lower pair first. A long high-target clip instead
/// probes near the passing region in that same opening round. Both keep the subsequent quality
/// bracket and judge unchanged.
fn first_round_probes(
    quiet: bool,
    colours: usize,
    frames: usize,
    frame_pixels: u64,
    target_hint: Option<f64>,
    prior: i32,
    indexed_palette: bool,
) -> Vec<i32> {
    let offsets = first_round_offsets(quiet, target_hint);
    if quiet && indexed_palette && target_hint.is_some_and(|target| target >= 72.0) {
        // The adjacent quiet probes supply the fit before the separate reduced
        // palette search. Avoid the distant low scout for this bounded class.
        offsets[1..].to_vec()
    } else if !quiet && wide_no_pass_step(frames, frame_pixels, target_hint) {
        let scout = prior_index(target_hint) + LONG_HIGH_SCOUT_MARGIN;
        vec![offsets[0], offsets[1], scout - prior]
    } else if !quiet
        && (257..=1024).contains(&colours)
        && (200_000..=2_000_000).contains(&frame_pixels)
        && target_hint.is_some_and(|target| target <= 82.0)
    {
        offsets[..2].to_vec()
    } else {
        offsets.to_vec()
    }
}
/// A bracket in which the bytes between the fail and the pass are under this share of the pass
/// is not worth another round.
const BRACKET_TOLERANCE: f64 = 0.01;
/// The same from the fourth round on.
const LATE_BRACKET_TOLERANCE: f64 = 0.03;
/// The first round held to `LATE_BRACKET_TOLERANCE`.
const LATE_ROUND: usize = 4;
/// A bracket this wide or narrower is probed at its inner indices, not in thirds.
const NARROW_BRACKET: i32 = 3;
/// Where the fit is trusted, a round probes it and this far under and over it (the scores are
/// noisy by about as much as an index is worth).
const HEDGE: i32 = 1;
/// Where nothing has passed, the second probe sits this far over the fit: the scores rise
/// slower than a line through the last two points says.
const STEP_UP: i32 = 4;
/// An expensive, long high-target animation can afford a wider scout: it avoids an entire
/// additional round when the score fit still falls short. Small clips keep the close scout,
/// which can find a smaller passing local-table island.
const LARGE_STEP_UP: i32 = 6;
const LARGE_STEP_PIXELS: u64 = 2_000_000;

fn wide_no_pass_step(frames: usize, frame_pixels: u64, target: Option<f64>) -> bool {
    frames >= 16 && frame_pixels >= LARGE_STEP_PIXELS && target.is_some_and(|t| t >= 88.0)
}
/// Most indices a round moves from what it knows.
const MAX_STEP: i32 = 40;
/// Most probes of a round after the first.
const ROUND_WIDTH: usize = 3;
/// A mapped temporal candidate this close to both score lines is worth one more probe: the
/// mapped palette can have a sharp quality step just above the unmapped search's prior.
const TEMPORAL_NEAR_MISS: f64 = 4.0;
/// Reuse completed search probes for small frame-adaptive repairs without retaining an unbounded
/// run of GIFs. Large animations never allocate this cache.
const FRAME_PROBE_CACHE_BYTES: usize = 1 << 20;
/// Keep speculative palette mapping small enough to run beside the remaining RD probes.
const PARALLEL_CAP_RESCUE_PIXELS: u64 = 500_000;
const MEDIUM_INDEXED_CUTS: &[usize] = &[15, 19, 23, 27, 29, 31, 63, 127];
const QUIET_PALETTE_CUTS: &[usize] = &[2, 3, 4, 7, 15, 31, 63, 127];

/// At most two mapped Exact encodes can overlap the ordinary RD probes. Bound
/// the additional canvas work independently of whether the source is grayscale.
fn gray_palette_shape(pixels: u64, frames: u64) -> bool {
    frames >= 2
        && (10_001..=plan::FOUR_TRIAL_CANVAS as u64).contains(&pixels)
        && (200_000..=2_000_000).contains(&pixels.saturating_mul(frames))
}

pub(crate) fn indexed_palette_shape(pixels: u64, frames: u64) -> bool {
    frames >= 16
        && (40_001..=200_000).contains(&pixels)
        && pixels.saturating_mul(frames) <= 8_000_000
}

pub(crate) fn parallel_palette_workspaces(pixels: u64, frames: u64) -> u64 {
    if cfg!(feature = "parallel")
        && (gray_palette_shape(pixels, frames) || indexed_palette_shape(pixels, frames))
    {
        palette_batch_width(pixels, frames as usize) as u64
    } else {
        0
    }
}

fn gray_palette_scout(job: &Job<'_>) -> bool {
    medium_indexed_palette(job)
        && gray_palette_shape(
            (job.analysis.width * job.analysis.height) as u64,
            job.source.frame_count() as u64,
        )
        && job
            .analysis
            .rgb
            .iter()
            .skip(1)
            .all(|&[r, g, b]| r == g && g == b)
}

/// A bounded palette/lambda alternative for long, globally indexed animations. Their small
/// colour books make fitting cheap, but their full-frame streams can repay narrower codes
/// even when a colour table is a negligible part of the file.
fn indexed_palette_rd(job: &Job<'_>) -> bool {
    job.effort != crate::Effort::Fast && quiet_indexed_palette(job)
}

fn quiet_indexed_palette(job: &Job<'_>) -> bool {
    let pixels = job.analysis.width * job.analysis.height;
    job.analysis.quiet
        && indexed_palette_shape(pixels as u64, job.source.frame_count() as u64)
        && (129..=255).contains(&job.prepared.palette.colours.len())
        && job.analysis.rgb.len() <= 256
}

fn medium_indexed_palette(job: &Job<'_>) -> bool {
    let pixels = job.analysis.width * job.analysis.height;
    job.effort != crate::Effort::Fast
        && !job.analysis.quiet
        && pixels > 10_000
        && (200_000..=2_000_000).contains(&(pixels * job.source.frame_count()))
        && (129..=255).contains(&job.prepared.palette.colours.len())
        && job.analysis.rgb.len() <= 256
}

fn frame_local_shape(canvas_pixels: usize, frames: usize, source_colours: usize) -> bool {
    canvas_pixels <= plan::RICH_LOCAL_AREA
        && (2..=8).contains(&frames)
        && source_colours > plan::LOCAL_MAX_COLOURS
}

fn frame_local_polishable(
    canvas_pixels: usize,
    frames: usize,
    source_colours: usize,
    winner: &[u8],
    verdict: Verdict,
) -> bool {
    // A rich global table is expensive to keep. A smaller or absent table merits a local
    // replan only when a passing score has headroom: the LZW stream can still improve even if
    // the header saves little, but speculative probes must not dominate low-target searches.
    let packed = winner.get(10).copied().unwrap_or(0x80);
    let rich_winner = packed & 0x80 != 0 && packed & 7 >= 6;
    let headroom = matches!(
        verdict,
        Verdict::Scored { mean, target, .. } if target >= 72.0 && mean >= target + 0.5
    );
    frame_local_shape(canvas_pixels, frames, source_colours)
        && write::table_bytes(source_colours + 1) * 100 >= winner.len() * 15
        && (rich_winner || headroom)
}

fn temporal_near_miss(verdict: Verdict) -> bool {
    matches!(
        verdict,
        Verdict::Scored {
            mean,
            worst,
            target,
            worst_allowance,
        } if mean + TEMPORAL_NEAR_MISS >= target
            && worst + TEMPORAL_NEAR_MISS >= target - worst_allowance
    )
}

/// The index the first probes are placed from for a target.
pub(crate) fn prior_index(target: Option<f64>) -> i32 {
    // Measured on the repository GIFs and the w8 corpus at Normal effort: screens and stickers
    // pass 75 from index 0 to 60, a floor holds most clips back at 38 to 82, the photographs
    // need 93 to 104. Each point of target moves the index by about 1.6.
    let t = target.unwrap_or(75.0);
    (96.0 + (t - 75.0) * 1.6).round() as i32
}

fn starting_prior(
    quiet: bool,
    colours: usize,
    frame_pixels: u64,
    direct_hint: Option<f64>,
    judge_hint: Option<f64>,
) -> i32 {
    let hint = direct_hint.or(judge_hint);
    // Busy low-target clips otherwise pay for a photographic 75-point opening. Retain
    // the established quiet/high-target placement and the small rich-colour exception.
    let low_target = hint.is_some_and(|target| target <= 72.0);
    let rich_high = colours > 257 && frame_pixels <= 100_000 && hint.is_some_and(|t| t >= 88.0);
    if !quiet && (low_target || rich_high) {
        prior_index(hint)
    } else {
        prior_index(direct_hint)
    }
}

/// Runs both closures, on two threads where the crate has rayon.
fn run_both<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    #[cfg(feature = "parallel")]
    {
        rayon::join(a, b)
    }
    #[cfg(not(feature = "parallel"))]
    {
        (a(), b())
    }
}

/// Runs every task, side by side where the crate has rayon, and returns the results in order.
fn run_all<'a, T: Send + 'a>(tasks: Vec<Box<dyn FnOnce() -> T + Send + 'a>>) -> Vec<T> {
    let mut tasks = tasks;
    match tasks.len() {
        0 => Vec::new(),
        1 => vec![tasks.remove(0)()],
        _ => {
            let first = tasks.remove(0);
            let (head, mut tail) = run_both(first, || run_all(tasks));
            tail.insert(0, head);
            tail
        }
    }
}

type LocalEncodeTask<'a> = Box<dyn FnOnce() -> Result<Option<plan::Encoded>, Failure> + Send + 'a>;

/// A hash of an output, to know a file the judge has seen (FNV-1a over 8-byte words).
fn fingerprint(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut words = bytes.chunks_exact(8);
    for word in &mut words {
        let word = u64::from_le_bytes(word.try_into().expect("chunks of 8"));
        hash = (hash ^ word).wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in words.remainder() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^ (bytes.len() as u64)
}


mod ledger;
mod policy;
mod state;
#[cfg(test)]
mod tests;

use ledger::*;
use policy::*;
use state::*;
pub(crate) use state::palette_batch_width;

pub(crate) fn run(
    source: &Animation,
    options: &Options<'_>,
    judge: &dyn Judge,
    target_hint: Option<f64>,
) -> Result<Outcome, Error> {
    let cyclic = crate::cycle::Judge {
        source,
        inner: judge,
    };
    run_inner::<true>(source, options, &cyclic, target_hint)
}

fn run_inner<const PALETTE_OVERLAP: bool>(
    source: &Animation,
    options: &Options<'_>,
    judge: &dyn Judge,
    target_hint: Option<f64>,
) -> Result<Outcome, Error> {
    let stop: Option<&dyn Stop> = options.stop;
    let settings = exact::Settings::new(options.compat, stop);
    let ceiling = (cfg!(feature = "parallel") && !options.lossy_only)
        .then(|| Arc::new(AtomicUsize::new(usize::MAX)));
    let exact_task = || -> Result<Option<Vec<u8>>, Error> {
        let result = match ceiling.as_ref() {
            Some(ceiling) => exact::encode_competing(source, &options.blocks, &settings, ceiling),
            None => exact::encode(source, &options.blocks, &settings).map(Some),
        };
        let bytes = result.map_err(|failure| match failure {
            exact::Failure::Stopped => Error::Stopped,
            exact::Failure::Unrepresentable { frame, colours } => {
                Error::Unrepresentable { frame, colours }
            }
            exact::Failure::Internal(what) => Error::Internal(what),
        })?;
        if let Some(bytes) = &bytes {
            verify::check(bytes, source, &options.blocks).map_err(Error::Internal)?;
        }
        Ok(bytes)
    };
    let lossy_task = || -> Result<Option<Lossy>, Error> {
        let analysis = Analysis::for_effort(source, options.effort);
        if !analysis.any_opaque {
            return Ok(None);
        }
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let k = crate::plan::search_for(options.effort).k;
        let Some(mut prepared) = Prepared::new(&analysis, &tree, k) else {
            return Ok(None);
        };
        if stop.is_some_and(|s| s.should_stop()) {
            return Ok(Some(Lossy {
                ledger: Ledger::new(options.max_bytes),
                encodes: 0,
                stopped: true,
                alternatives: Vec::new(),
            }));
        }
        let judge_hint = judge.target_hint();
        let hint = target_hint.or(judge_hint);
        let rgb_guard = options.effort == crate::Effort::Fast
            && hint.is_some_and(|target| target <= 75.0)
            && prepared.guard_exact_rgb(&analysis);
        let job = Job {
            selected_error: false,
            source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &options.blocks,
            compat: options.compat,
            effort: options.effort,
            stop,
        };
        let max = i32::from(LambdaIndex::MAX.0);
        let (width, height) = source.canvas();
        let frame_pixels = u64::from(width) * u64::from(height) * source.frame_count() as u64;
        let frame_probes = (job.effort != crate::Effort::Fast
            && judge.supports_frame_feedback()
            && frame_pixels <= 100_000
            && (3..=16).contains(&source.frame_count()))
        .then(Vec::new);
        let mut state = State {
            ledger: Ledger {
                ceiling: ceiling.clone(),
                ..Ledger::new(options.max_bytes)
            },
            tried: Vec::new(),
            known: Vec::new(),
            frame_probes,
            encodes: 0,
            stopped: false,
        };
        let mut early_opening = None;
        if let Some(target) = hint {
            if let Some((cut, mut early)) =
                reduced_first(&job, &tree, judge, target, &state.ledger)?
            {
                // Fast spends only the reduced opening budget when it already has
                // a passing result. Normal also looks for a tight quality bracket.
                let fast_winner =
                    job.effort == crate::Effort::Fast && early.ledger.winner.is_some();
                if early.stopped || fast_winner || reduced_first_is_ready(&early.ledger, target) {
                    return Ok(Some(Lossy {
                        ledger: early.ledger,
                        encodes: early.encodes,
                        stopped: early.stopped,
                        alternatives: Vec::new(),
                    }));
                }
                state.encodes += early.encodes;
                state.ledger.judged += early.ledger.judged;
                state.known.append(&mut early.known);
                // Charge completed work once. Keep the passing bytes already retained
                // here, but no additional failed-file payload, until the matching cut resumes.
                early.encodes = 0;
                early.ledger.judged = 0;
                early.ledger.near = None;
                early_opening = Some((cut, early));
            }
        }
        let long_high = !analysis.quiet
            && source.frame_count() >= 16
            && frame_pixels >= LARGE_STEP_PIXELS
            && hint.is_some_and(|target| target >= 82.0);
        let prior = if indexed_palette_rd(&job) || long_high {
            prior_index(hint)
        } else {
            starting_prior(
                analysis.quiet,
                analysis.rgb.len(),
                frame_pixels,
                target_hint,
                judge_hint,
            )
        };
        let first_round = first_round_probes(
            analysis.quiet,
            analysis.rgb.len(),
            source.frame_count(),
            frame_pixels,
            hint,
            prior,
            indexed_palette_rd(&job),
        );
        let mut first_round: Vec<_> = if rgb_guard {
            vec![0, 32, 64]
        } else {
            first_round
                .into_iter()
                .map(|offset| prior + offset)
                .collect()
        };
        if rgb_guard {
            state.round(&job, judge, vec![0], max)?;
            if state.stopped || state.ledger.winner.is_some() {
                first_round.clear();
            }
        }
        // This class always uses the same palette ladder. It can start beside the
        // first RD probes; neither branch needs the other's intermediate result.
        let speculative: Option<PaletteSpeculation> = if PALETTE_OVERLAP && gray_palette_scout(&job)
        {
            let first_known = state.known.len();
            let mut palette = State {
                ledger: Ledger::new(options.max_bytes),
                tried: Vec::new(),
                known: state.known.clone(),
                frame_probes: None,
                encodes: 0,
                stopped: false,
            };
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!("stable grayscale palette beside the complete RD search");
            }
            let (rd, mapped) = run_both(
                || {
                    state.round(&job, judge, first_round, max)?;
                    state.more_rounds(&job, judge, max)
                },
                || {
                    palette.palette_candidates(
                        &job,
                        &tree,
                        judge,
                        MEDIUM_INDEXED_CUTS,
                        !options.lossy_only,
                    )
                },
            );
            rd?;
            Some((palette, first_known, mapped))
        } else {
            state.round(&job, judge, first_round, max)?;
            if PALETTE_OVERLAP && indexed_palette_rd(&job) {
                state.indexed_refinement(
                    &job,
                    &tree,
                    judge,
                    !options.lossy_only,
                    &mut early_opening,
                )?
            } else {
                // A narrower palette has its own score fit. Keep the ordinary curve's
                // first-round points when it does not take the remaining budget.
                let narrower = if !state.stopped {
                    state.reduced_palette_candidate(&job, &tree, judge, &mut early_opening)?
                } else {
                    false
                };
                if narrower {
                    None
                } else if !state.stopped
                    && cap_palette_scout(&state.ledger, analysis.quiet, frame_pixels, job.effort)
                {
                    Some(state.cap_refinement(&job, &tree, judge, max, !options.lossy_only)?)
                } else {
                    state.more_rounds(&job, judge, max)?;
                    None
                }
            }
        };
        let cuts = if medium_indexed_palette(&job) {
            MEDIUM_INDEXED_CUTS
        } else {
            palette_cuts(
                analysis.quiet,
                frame_pixels,
                state.ledger.winner.as_ref(),
                state.ledger.over_cap.is_some(),
            )
        };
        if let Some((palette, first_known, mapped)) = speculative {
            state.encodes += palette.encodes;
            state.ledger.judged += palette.ledger.judged;
            let use_palette = !state.stopped && !cuts.is_empty();
            // With a later RD winner at or below the speculative palette winner, the normal
            // byte ceiling would have kept scanning larger cuts. Replay that ladder so the
            // speculation cannot hide a still-smaller later palette candidate.
            let replay = use_palette && needs_palette_replay(&state.ledger, &palette.ledger);
            if use_palette {
                state.stopped |= palette.stopped;
                mapped?;
                state
                    .known
                    .extend(palette.known.into_iter().skip(first_known));
                if replay && !state.stopped {
                    state.palette_candidates(&job, &tree, judge, cuts, !options.lossy_only)?;
                }
                // Replay recovers candidates the tighter ceiling would have reached.
                // It must not discard a smaller passing file already found by the scout.
                if let Some(winner) = palette.ledger.winner {
                    state.ledger.keep_kept(winner, false);
                }
                if let Some(near) = palette.ledger.near {
                    state.ledger.keep_kept(near, false);
                }
            }
        } else if !state.stopped {
            state.palette_candidates(&job, &tree, judge, cuts, !options.lossy_only)?;
        }
        if !state.stopped && analysis.noise_like && frame_pixels <= 2_000_000 {
            state.temporal_candidate(&job, judge)?;
        }
        if !state.stopped {
            state.frame_adaptive_candidate(&job, judge, frame_pixels)?;
        }
        if !state.stopped {
            state.frame_local_candidate(&job, judge)?;
        }
        // On compact animations, little RD score headroom does not rule out a
        // smaller, clearer stable palette. Try that bounded ladder last when the
        // ordinary policy skipped it, retaining every earlier search result.
        if !state.stopped
            && cuts.is_empty()
            && job.effort != crate::Effort::Fast
            && source.frame_count() <= 16
            && frame_pixels <= 50_000
            && state.ledger.winner.is_some()
        {
            state.palette_candidates(
                &job,
                &tree,
                judge,
                &[15, 31, 63, 127],
                !options.lossy_only,
            )?;
        }
        if !state.stopped {
            state.tiny_plateau_candidate(&job, &tree, judge, frame_pixels, max)?;
        }
        if let Some((_, early)) = early_opening {
            if let Some(winner) = early.ledger.winner {
                state.ledger.keep_kept(winner, false);
            }
        }
        // Fit compensation independently: its scores cannot describe the original curve.
        if !state.stopped && job.effort != crate::Effort::Fast {
            if let Some(pass) = state.ledger.lowest_passing() {
                let alternative = Job {
                    selected_error: true,
                    ..job
                };
                let cap = state
                    .ledger
                    .winner
                    .as_ref()
                    .map(|w| w.bytes.len().saturating_sub(1))
                    .or(state.ledger.cap);
                let mut compensated = State {
                    ledger: Ledger::new(cap),
                    tried: Vec::new(),
                    known: state.known.clone(),
                    frame_probes: None,
                    encodes: 0,
                    stopped: false,
                };
                compensated.round(
                    &alternative,
                    judge,
                    vec![pass.k - 16, pass.k, pass.k + 16],
                    max,
                )?;
                if !compensated.stopped {
                    if let Next::Probe(ks) =
                        next_round(&compensated.ledger, &compensated.tried, max, 2)
                    {
                        compensated.round(&alternative, judge, ks, max)?;
                    }
                }
                state.encodes += compensated.encodes;
                state.stopped |= compensated.stopped;
                state.ledger.judged += compensated.ledger.judged;
                if let Some(winner) = compensated.ledger.winner {
                    state.ledger.keep_kept(winner, false);
                }
            }
        }
        let mut alternatives = Vec::new();
        for (_, bytes) in state.frame_probes.unwrap_or_default() {
            if let Some((_, verdict)) = state
                .known
                .iter()
                .find(|(seen, _)| *seen == fingerprint(&bytes))
                .filter(|(_, verdict)| verdict.passes())
            {
                if !alternatives.iter().any(|kept: &Kept| kept.bytes == bytes) {
                    alternatives.push(Kept {
                        bytes,
                        verdict: *verdict,
                        moments: None,
                    });
                }
            }
        }
        alternatives.sort_by_key(|kept| kept.bytes.len());
        Ok(Some(Lossy {
            ledger: state.ledger,
            encodes: state.encodes,
            stopped: state.stopped,
            alternatives,
        }))
    };

    // The Exact encode is not needed until the end: it runs beside the analysis and every probe.
    let (exact_result, lossy) = if options.lossy_only {
        (None, lossy_task())
    } else {
        let (exact, lossy) = run_both(exact_task, lossy_task);
        (Some(exact), lossy)
    };
    let mut lossy = lossy?;
    // Exact may stop after the judge has retained a usable lossy file. Keep it subject to
    // the same final frame checks. Unrepresentable builder input may still work with lossy.
    let mut encodes = 0u32;
    let mut exact_bytes = match (exact_result, &mut lossy) {
        (None, _) => None,
        (Some(Ok(bytes)), _) => {
            encodes += 1;
            bytes
        }
        (Some(Err(Error::Unrepresentable { .. })), Some(_)) => None,
        (Some(Err(Error::Stopped)), Some(lossy)) if lossy.ledger.winner.is_some() => {
            lossy.stopped = true;
            None
        }
        (Some(Err(error)), _) => return Err(error),
    };
    match lossy {
        None => finish(
            source,
            Ledger::new(options.max_bytes),
            exact_bytes,
            options,
            encodes,
            false,
        ),
        Some(mut lossy) => {
            let exact_wins = exact_bytes.as_ref().is_some_and(|exact| {
                lossy.ledger.fits(exact.len())
                    && lossy
                        .ledger
                        .winner
                        .as_ref()
                        .is_none_or(|winner| exact.len() <= winner.bytes.len())
            });
            if !exact_wins
                && repair_compact_winner(source, options, judge, &mut lossy)?
                && !lossy.stopped
                && exact_bytes.is_none()
                && !options.lossy_only
            {
                let bytes = match exact::encode(source, &options.blocks, &settings) {
                    Ok(bytes) => Some(bytes),
                    Err(exact::Failure::Unrepresentable { .. }) => None,
                    Err(exact::Failure::Stopped) => {
                        lossy.stopped = true;
                        None
                    }
                    Err(exact::Failure::Internal(what)) => return Err(Error::Internal(what)),
                };
                encodes += 1;
                if let Some(bytes) = &bytes {
                    verify::check(bytes, source, &options.blocks).map_err(Error::Internal)?;
                }
                exact_bytes = bytes;
            }
            finish(
                source,
                lossy.ledger,
                exact_bytes,
                options,
                encodes + lossy.encodes,
                lossy.stopped,
            )
        }
    }
}

