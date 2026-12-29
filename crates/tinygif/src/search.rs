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

/// One probe's result.
struct Probe {
    k: i32,
    bytes: Vec<u8>,
    verdict: Verdict,
    /// The judge was asked; false when another probe supplied the same file's verdict.
    judged: bool,
    /// Unverified planned moments (checked lazily only if this probe wins).
    moments: Option<Vec<crate::plan::Moment>>,
}

/// What the search keeps of a probe once the next ones are in.
#[derive(Clone, Copy, Debug)]
struct Point {
    k: i32,
    len: usize,
    /// (mean, worst); None for a structural failure.
    scores: Option<(f64, f64)>,
    passed: bool,
}

struct Kept {
    bytes: Vec<u8>,
    verdict: Verdict,
    moments: Option<Vec<crate::plan::Moment>>,
}

struct Ledger {
    ceiling: Option<Arc<AtomicUsize>>,
    cap: Option<usize>,
    points: Vec<Point>,
    /// The smallest output that passed and fits the cap.
    winner: Option<Kept>,
    /// The smallest output that passed but is over the cap.
    over_cap: Option<usize>,
    /// The smallest output under the cap that did not pass.
    near: Option<Kept>,
    target: Option<(f64, f64)>,
    judged: u32,
    /// Ordinary passing palette that stopped its ladder, before gray refinement.
    palette_stop_len: Option<usize>,
}

impl Ledger {
    fn new(cap: Option<usize>) -> Ledger {
        Ledger {
            ceiling: None,
            cap,
            points: Vec::new(),
            winner: None,
            over_cap: None,
            near: None,
            target: None,
            judged: 0,
            palette_stop_len: None,
        }
    }

    fn fits(&self, len: usize) -> bool {
        self.cap.is_none_or(|cap| len <= cap)
    }

    fn record(&mut self, probe: Probe) {
        let len = probe.bytes.len();
        let passed = probe.verdict.passes();
        let scores = match probe.verdict {
            Verdict::Scored {
                mean,
                worst,
                target,
                worst_allowance,
            } => {
                self.target = Some((target, worst_allowance));
                // Rounded to 0.01 so that the last bit of a score cannot change a decision.
                Some((round2(mean), round2(worst)))
            }
            Verdict::Fail(_) => None,
        };
        self.points.push(Point {
            k: probe.k,
            len,
            scores,
            passed,
        });
        self.keep_with_moments(probe.bytes, probe.verdict, probe.judged, probe.moments);
    }

    /// Palette-size candidates have no lambda index and must not enter the lambda fit.
    fn keep(&mut self, bytes: Vec<u8>, verdict: Verdict, judged: bool) {
        self.keep_with_moments(bytes, verdict, judged, None);
    }

    fn keep_kept(&mut self, kept: Kept, judged: bool) {
        self.keep_with_moments(kept.bytes, kept.verdict, judged, kept.moments);
    }

    fn keep_with_moments(
        &mut self,
        bytes: Vec<u8>,
        verdict: Verdict,
        judged: bool,
        moments: Option<Vec<crate::plan::Moment>>,
    ) {
        self.judged += u32::from(judged);
        let len = bytes.len();
        let passed = verdict.passes();
        if passed {
            if self.fits(len) {
                if self.winner.as_ref().is_none_or(|w| len < w.bytes.len()) {
                    // Exact wins byte ties; every live lineage must exceed this file.
                    if let Some(ceiling) = &self.ceiling {
                        ceiling.fetch_min(len.saturating_add(1), Ordering::Relaxed);
                    }
                    self.winner = Some(Kept {
                        bytes,
                        verdict,
                        moments,
                    });
                }
            } else if self.over_cap.is_none_or(|o| len < o) {
                self.over_cap = Some(len);
            }
        } else if self.fits(len) && self.near.as_ref().is_none_or(|n| len < n.bytes.len()) {
            self.near = Some(Kept {
                bytes,
                verdict,
                moments,
            });
        }
    }

    /// The highest index under `below` that did not pass.
    fn failing_below(&self, below: i32) -> Option<Point> {
        self.points
            .iter()
            .filter(|p| !p.passed && p.k < below)
            .max_by_key(|p| p.k)
            .copied()
    }

    /// The output at the lowest passing index is no smaller than the next passing one above
    /// it. This is only a local turn in the byte curve, not proof about all lower indices.
    fn lower_is_not_smaller(&self, lowest: Point) -> bool {
        self.next_passing_above(lowest)
            .is_some_and(|above| lowest.len >= above.len)
    }

    /// A failed higher index after a lower one has passed proves the quality curve is not
    /// monotone either. Such a turn is a reason to scout below a local byte-size turn.
    fn has_failing_above(&self, k: i32) -> bool {
        self.points.iter().any(|point| !point.passed && point.k > k)
    }

    fn next_passing_above(&self, lowest: Point) -> Option<Point> {
        self.points
            .iter()
            .filter(|p| p.passed && p.k > lowest.k)
            .min_by_key(|p| p.k)
            .copied()
    }

    /// The lowest index that passed.
    fn lowest_passing(&self) -> Option<Point> {
        self.points
            .iter()
            .filter(|p| p.passed)
            .min_by_key(|p| p.k)
            .copied()
    }

    /// The highest index probed.
    fn highest(&self) -> Option<i32> {
        self.points.iter().map(|p| p.k).max()
    }

    /// The index at which a series (mean, or worst) is fitted to reach `goal`, interpolating
    /// between the two points that bracket it, extrapolating from the two nearest otherwise.
    fn fit(&self, goal: f64, series: impl Fn(&Point) -> Option<f64>) -> Option<f64> {
        let mut pts: Vec<(f64, f64)> = self
            .points
            .iter()
            .filter_map(|p| series(p).map(|s| (f64::from(p.k), s)))
            .collect();
        if pts.is_empty() {
            return None;
        }
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let below = pts.iter().rev().find(|p| p.1 < goal).copied();
        let above = pts.iter().find(|p| p.1 >= goal).copied();
        let slope_of = |a: (f64, f64), b: (f64, f64)| {
            let s = (b.1 - a.1) / (b.0 - a.0);
            if s.is_finite() && s > 0.1 {
                s
            } else {
                DEFAULT_SLOPE
            }
        };
        Some(match (below, above) {
            (Some(lo), Some(hi)) if hi.0 > lo.0 => lo.0 + (goal - lo.1) / slope_of(lo, hi),
            (Some(lo), _) => {
                let other = pts.iter().rev().find(|p| p.0 < lo.0).copied();
                let slope = other.map_or(DEFAULT_SLOPE, |o| slope_of(o, lo));
                lo.0 + (goal - lo.1) / slope
            }
            (None, Some(hi)) => {
                let other = pts.iter().find(|p| p.0 > hi.0).copied();
                let slope = other.map_or(DEFAULT_SLOPE, |o| slope_of(hi, o));
                hi.0 + (goal - hi.1) / slope
            }
            (None, None) => unreachable!("a non-empty list has a point on one side"),
        })
    }

    /// The index to try next: where the mean and the worst frame (fitted separately) reach the
    /// passing line plus the margin, and above every index that is known not to pass.
    fn aim(&self) -> Option<i32> {
        self.estimate_index(AIM_MARGIN).map(|k| k.ceil() as i32)
    }

    fn estimate_index(&self, margin: f64) -> Option<f64> {
        let (target, allowance) = self.target?;
        let mean = self.fit(target + margin, |p| p.scores.map(|s| s.0));
        let worst = self.fit(target - allowance + margin, |p| p.scores.map(|s| s.1));
        let mut k = match (mean, worst) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };
        // A structural failure raises the floor.
        if let Some(fail) = self
            .points
            .iter()
            .filter(|p| p.scores.is_none())
            .map(|p| p.k)
            .max()
        {
            k = k.max(f64::from(fail) + 1.0);
        }
        Some(k)
    }

    /// Two scored ordinary opening misses close enough to guide indexed refinement.
    fn indexed_opening_misses(&self) -> Option<(Point, Point)> {
        let [low, high] = self.points.as_slice() else {
            return None;
        };
        let (target, allowance) = self.target?;
        let (low_mean, low_worst) = low.scores?;
        let (high_mean, high_worst) = high.scores?;
        if low.passed
            || high.passed
            || low.k >= high.k
            || low.len >= high.len
            || !(low_mean < high_mean
                && low_worst <= high_worst
                && high_worst >= target - allowance)
            || !(0.0..=3.0).contains(&(target - high_mean))
        {
            return None;
        }
        Some((*low, *high))
    }

    /// Estimate where the ordinary byte curve reaches a separately judged winner.
    fn indexed_tail_limit(&self) -> Option<f64> {
        let (low, high) = self.indexed_opening_misses()?;
        let winner = self.winner.as_ref()?.bytes.len();
        let bytes_per_step = (high.len - low.len) as f64 / f64::from(high.k - low.k);
        // Give an extrapolated file two percent of headroom against measured bytes.
        let ceiling = winner.saturating_add(winner / 50);
        Some(f64::from(high.k) + (ceiling as f64 - high.len as f64) / bytes_per_step)
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The verdicts of files an earlier round already had judged, by fingerprint.
type Known = Vec<(u64, Verdict)>;

struct EncodedProbe {
    k: i32,
    bytes: Vec<u8>,
    print: u64,
    started: crate::clock::Instant,
    moments: Option<Vec<crate::plan::Moment>>,
}

impl EncodedProbe {
    fn assess(self, judge: &dyn Judge, known: &[(u64, Verdict)]) -> Result<Probe, Error> {
        let (verdict, judged) = match known.iter().find(|(seen, _)| *seen == self.print) {
            Some((_, verdict)) => (*verdict, false),
            None => (judge.assess(&self.bytes).map_err(Error::Judge)?, true),
        };
        Ok(self.finish(verdict, judged))
    }

    fn finish(self, verdict: Verdict, judged: bool) -> Probe {
        if std::env::var_os("TINYGIF_TRACE").is_some() {
            eprintln!(
                "lambda {}: {} bytes, {} ms, {verdict:?}",
                self.k,
                self.bytes.len(),
                self.started.elapsed().as_millis()
            );
        }
        Probe {
            k: self.k,
            bytes: self.bytes,
            verdict,
            judged,
            moments: self.moments,
        }
    }
}

fn encode_probe(job: &Job<'_>, k: i32) -> Result<EncodedProbe, Error> {
    let started = crate::clock::Instant::now();
    let mut encoded =
        plan::encode(job, LambdaIndex::clamped(k)).map_err(|failure| match failure {
            Failure::Stopped => Error::Stopped,
            Failure::Internal(what) => Error::Internal(what),
        })?;
    // Full GIF decode verification is deferred until a candidate actually wins (or is
    // retained for frame repair), avoiding wasted full decodes on rejected probes.
    crate::cycle::finish_probe(job, &mut encoded).map_err(|failure| match failure {
        Failure::Stopped => Error::Stopped,
        Failure::Internal(what) => Error::Internal(what),
    })?;
    let print = fingerprint(&encoded.bytes);
    Ok(EncodedProbe {
        k,
        bytes: encoded.bytes,
        print,
        started,
        moments: Some(encoded.moments),
    })
}

fn probe(job: &Job<'_>, judge: &dyn Judge, k: i32, known: &Known) -> Result<Probe, Error> {
    encode_probe(job, k)?.assess(judge, known)
}

enum RoundProbe {
    Judged(Probe),
    Duplicate { encoded: EncodedProbe, owner: i32 },
}

fn resolve_round(
    results: Vec<Result<RoundProbe, Error>>,
    judge: &dyn Judge,
) -> Vec<Result<Probe, Error>> {
    // A fingerprint only claims an assessment. Compare full bytes before sharing its
    // completed verdict; a collision or a failed owner still asks the judge normally.
    let shared: Vec<_> = results
        .iter()
        .map(|result| match result {
            Ok(RoundProbe::Duplicate { encoded, owner }) => results.iter().find_map(|result| {
                if let Ok(RoundProbe::Judged(probe)) = result {
                    if probe.k == *owner && probe.bytes == encoded.bytes {
                        return Some(probe.verdict);
                    }
                }
                None
            }),
            _ => None,
        })
        .collect();
    results
        .into_iter()
        .zip(shared)
        .map(|(result, shared)| match result? {
            RoundProbe::Judged(probe) => Ok(probe),
            RoundProbe::Duplicate { encoded, .. } => match shared {
                Some(verdict) => Ok(encoded.finish(verdict, false)),
                None => encoded.assess(judge, &[]),
            },
        })
        .collect()
}

type PaletteSpeculation = (State, usize, Result<(), Error>);

/// What the lossy half of a search found.
struct Lossy {
    ledger: Ledger,
    encodes: u32,
    stopped: bool,
    /// Already-judged alternatives moved from the bounded frame-probe cache.
    alternatives: Vec<Kept>,
}

fn reduced_first(
    job: &Job<'_>,
    tree: &PaletteTree,
    judge: &dyn Judge,
    target: f64,
    parent: &Ledger,
) -> Result<Option<(usize, State)>, Error> {
    if job.effort == crate::Effort::Max
        || !quiet_indexed_palette(job)
        || job.analysis.width * job.analysis.height < 80_000
    {
        return Ok(None);
    }
    let (cut, mut k) = match target {
        68.0 => (15, 81),
        72.0 => (31, 78),
        75.0 => (31, 84),
        82.0 => (31, 99),
        88.0 => (63, 114),
        _ => return Ok(None),
    };
    let fast = job.effort == crate::Effort::Fast;
    let lower_opening = fast && matches!(target, 68.0 | 75.0);
    if lower_opening {
        // Start a quarter octave lower at the low and middle presets,
        // where a passing opening often leaves excess quality headroom.
        k -= 4;
    }
    let Some(prepared) = Prepared::with_cut(job.analysis, tree, job.prepared.k, cut) else {
        return Ok(None);
    };
    let reduced = Job {
        selected_error: false,
        prepared: &prepared,
        ..*job
    };
    let mut state = State {
        // A passing result is retained even if the ordinary search follows.
        ledger: Ledger {
            ceiling: parent.ceiling.clone(),
            ..Ledger::new(parent.cap)
        },
        tried: Vec::new(),
        known: Vec::new(),
        frame_probes: None,
        encodes: 0,
        stopped: false,
    };
    let max = i32::from(LambdaIndex::MAX.0);
    for round in 0..3 {
        state.round(&reduced, judge, vec![k], max)?;
        if state.stopped {
            break;
        }
        if reduced_first_is_ready(&state.ledger, target) {
            if fast {
                break;
            }
            if let Some(pass) = state.ledger.lowest_passing() {
                let lower = pass.k - 1;
                if lower >= 0
                    && !state.tried.contains(&lower)
                    && pass.scores.is_some_and(|(mean, _)| mean > target + 0.25)
                {
                    state.round(&reduced, judge, vec![lower], max)?;
                }
            }
            break;
        }
        let Some(aim) = state.ledger.estimate_index(0.25) else {
            break;
        };
        // Fast uses one octave of downward room for the first passing
        // observation, while keeping the same search after a failed opening.
        let drop = if fast && round == 0 && state.ledger.winner.is_some() {
            16
        } else {
            8
        };
        let mut next = (aim.round() as i32).clamp(k - drop, k + 12).clamp(0, max);
        if lower_opening && round == 1 && state.ledger.winner.is_some() {
            let bracket = state.ledger.lowest_passing().and_then(|pass| {
                state
                    .ledger
                    .failing_below(pass.k)
                    .filter(|fail| fail.scores.is_some() && pass.k - fail.k >= 3)
                    .map(|fail| (fail, pass))
            });
            if let Some((fail, pass)) = bracket {
                // This is the last probe. A rounded crossing can miss twice,
                // so use the upper half of the remaining passing bracket.
                next = next.max((fail.k + pass.k + 1) / 2);
            }
        }
        if state.tried.contains(&next) {
            break;
        }
        k = next;
    }
    Ok(Some((cut, state)))
}

fn reduced_first_is_ready(ledger: &Ledger, target: f64) -> bool {
    let Some(winner) = &ledger.winner else {
        return false;
    };
    if matches!(winner.verdict, Verdict::Scored { mean, .. } if mean <= target + 0.8) {
        return true;
    }
    let Some(pass) = ledger
        .lowest_passing()
        .filter(|point| ledger.fits(point.len))
    else {
        return false;
    };
    // Adjacent scored points leave no untested index in this bracket. Require
    // a small, monotone byte step and keep the normal search for a reversal.
    !ledger.has_failing_above(pass.k)
        && ledger.failing_below(pass.k).is_some_and(|fail| {
            fail.scores.is_some()
                && fail.k + 1 == pass.k
                && fail.len <= pass.len
                && (pass.len - fail.len) as u64 * 100 <= pass.len as u64 * 2
        })
}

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

struct State {
    ledger: Ledger,
    tried: Vec<i32>,
    known: Known,
    /// Completed lambda probes retained only when frame-adaptive repair can use them.
    frame_probes: Option<Vec<(i32, Vec<u8>)>>,
    encodes: u32,
    stopped: bool,
}

fn remember_frame_probe(cache: &mut Vec<(i32, Vec<u8>)>, k: i32, bytes: &[u8]) {
    let held: usize = cache.iter().map(|(_, output)| output.len()).sum();
    if bytes.len() <= FRAME_PROBE_CACHE_BYTES.saturating_sub(held) {
        cache.push((k, bytes.to_vec()));
    }
}

/// A busy animation can hit a spatial floor, or pass only with files over the byte cap.
/// A stable palette is another way past either failure, but keep its work on small clips.
fn palette_cuts(
    quiet: bool,
    frame_pixels: u64,
    winner: Option<&Kept>,
    passing_over_cap: bool,
) -> &'static [usize] {
    if quiet {
        // A small icon can afford intermediate cuts inside the same 32-slot GIF table.
        // The 15-to-31 jump otherwise skips the first palette that may pass the judge.
        if frame_pixels <= 100_000 {
            return &[2, 3, 4, 7, 15, 19, 23, 27, 31, 63, 127];
        }
        return QUIET_PALETTE_CUTS;
    }
    let overshoots = winner.is_some_and(
        |w| matches!(w.verdict, Verdict::Scored { mean, target, .. } if mean >= target + 5.0),
    );
    // An over-cap pass asks for rescue only when there is no smaller passing RD result.
    // Otherwise merely adding a roomy cap would change an already-uncapped answer.
    let needs_cap_rescue = winner.is_none() && passing_over_cap;
    if frame_pixels <= 2_000_000 && (needs_cap_rescue || overshoots) {
        &[15, 31, 63, 127]
    } else {
        &[]
    }
}

fn cap_palette_scout(
    ledger: &Ledger,
    quiet: bool,
    frame_pixels: u64,
    effort: crate::Effort,
) -> bool {
    // Failing RD probes can already be too large. The fixed ladder needs only
    // this byte ceiling; its result is merged only if the final RD policy uses it.
    (effort != crate::Effort::Fast || ledger.lowest_passing().is_some())
        && !quiet
        && frame_pixels <= PARALLEL_CAP_RESCUE_PIXELS
        && ledger.cap.is_some()
        && ledger.winner.is_none()
        && ledger.target.is_some_and(|(target, _)| target <= 82.0)
        && ledger.points.iter().any(|point| !ledger.fits(point.len))
}

fn needs_palette_replay(rd: &Ledger, speculative: &Ledger) -> bool {
    let required_cap = rd
        .winner
        .as_ref()
        .map(|winner| winner.bytes.len().saturating_sub(1))
        .into_iter()
        .chain(rd.cap)
        .min();
    if speculative
        .cap
        .is_some_and(|cap| required_cap.is_none_or(|required| required > cap))
    {
        return true;
    }
    if let (Some(winner), Some(stop_len)) = (&rd.winner, speculative.palette_stop_len) {
        // Gray refinement can undercut RD even though the ordinary passing file
        // would have exceeded RD's byte ceiling and never stopped the serial ladder.
        return winner.bytes.len() <= stop_len;
    }
    rd.winner
        .as_ref()
        .zip(speculative.winner.as_ref())
        .is_some_and(|(rd, mapped)| rd.bytes.len() <= mapped.bytes.len())
}

fn cap_palette_can_bound(ledger: &Ledger) -> bool {
    let Some(pass) = ledger.lowest_passing() else {
        return false;
    };
    ledger.winner.is_none()
        && !ledger.has_failing_above(pass.k)
        && ledger
            .failing_below(pass.k)
            .is_some_and(|fail| !ledger.fits(fail.len))
}

/// Build one stable-palette candidate. A judge may reject the displayed mapped frames before
/// LZW coding; every candidate it does not reject still goes through the byte judge.
fn encode_palette_candidate(
    job: &Job<'_>,
    colours: &[[u8; 3]],
    judge: &dyn Judge,
    smaller_than: Option<usize>,
    exact_beside: bool,
) -> Result<Option<Vec<u8>>, Error> {
    let started = crate::clock::Instant::now();
    let trace = std::env::var_os("TINYGIF_TRACE").is_some();
    let labs: Vec<_> = colours
        .iter()
        .map(|&c| crate::percept::lab_of_rgb(c))
        .collect();
    let mapped_colours: Vec<Px> = job
        .analysis
        .lab
        .iter()
        .enumerate()
        .map(|(id, &lab)| {
            if id == 0 {
                return Px::TRANSPARENT;
            }
            let nearest = labs
                .iter()
                .enumerate()
                .min_by_key(|(_, other)| crate::percept::distance2(lab, **other))
                .expect("nonempty palette")
                .0;
            Px::rgb(colours[nearest])
        })
        .collect();
    let colour_map_done = started.elapsed();
    // This mapping has the same pictures as the input. Exact is already encoding those pictures
    // beside the search, so coding the mapped copy can only repeat its planned output. Check the
    // original pixels as well as the colour book: a very large book may have been posterised.
    if exact_beside
        && mapped_colours
            .iter()
            .enumerate()
            .skip(1)
            .all(|(id, &pixel)| pixel == Px::rgb(job.analysis.rgb[id]))
        && job.analysis.ids.iter().enumerate().all(|(t, ids)| {
            let original = job.source.frame(t).expect("in range").0;
            ids.iter()
                .zip(original)
                .all(|(&id, &pixel)| mapped_colours[id as usize] == pixel)
        })
    {
        if trace {
            eprintln!("palette {}: same pixels as Exact", colours.len());
        }
        return Ok(None);
    }
    let (width, height) = job.source.canvas();
    let mut builder = Animation::builder(width, height).repeat(job.source.repeat());
    for (t, ids) in job.analysis.ids.iter().enumerate() {
        if job.stop.is_some_and(|s| s.should_stop()) {
            return Err(Error::Stopped);
        }
        let pixels: Vec<_> = ids.iter().map(|&id| mapped_colours[id as usize]).collect();
        if t == 0 && judge.rejects_exact_first_frame((width, height), &pixels) {
            if trace {
                eprintln!(
                    "palette {}: first frame rejected in {} ms",
                    colours.len(),
                    started.elapsed().as_millis()
                );
            }
            return Ok(None);
        }
        builder.push_pixels(pixels, job.source.frame(t).expect("in range").1)?;
    }
    let mapped = builder.finish_with_cycle(Some(job.source))?;
    let animation_done = started.elapsed();
    if judge.rejects_exact_preview(&mapped) {
        if trace {
            eprintln!(
                "palette {}: rejected before encode in {} ms",
                colours.len(),
                started.elapsed().as_millis()
            );
        }
        return Ok(None);
    }
    let preview_done = started.elapsed();
    let mut settings = exact::Settings::new(job.compat, job.stop);
    settings.compact_palette = (65..=127).contains(&colours.len());
    let encoded = match smaller_than {
        Some(limit) => exact::encode_smaller_than(&mapped, job.blocks, &settings, limit),
        None => exact::encode(&mapped, job.blocks, &settings).map(Some),
    };
    let exact_done = started.elapsed();
    let bytes = match encoded {
        Ok(Some(bytes)) => bytes,
        Ok(None) => {
            if trace {
                eprintln!(
                    "palette {}: cannot beat byte ceiling in {} ms",
                    colours.len(),
                    started.elapsed().as_millis()
                );
            }
            return Ok(None);
        }
        Err(exact::Failure::Stopped) => return Err(Error::Stopped),
        // A mapped view can require a cyclic history its composed-picture plan
        // cannot express. The original source's other candidates remain usable.
        Err(exact::Failure::Unrepresentable { colours: 0, .. }) if job.source.cycle().is_some() => {
            return Ok(None);
        }
        // At most 127 opaque colours and T are used across the whole animation.
        Err(_) => return Err(Error::Internal("palette candidate could not be encoded")),
    };
    verify::check(&bytes, &mapped, job.blocks).map_err(Error::Internal)?;
    if trace {
        let verified = started.elapsed();
        eprintln!(
            "palette stages {}: colour-map={}us animation={}us preview={}us exact={}us verify={}us",
            colours.len(),
            colour_map_done.as_micros(),
            (animation_done - colour_map_done).as_micros(),
            (preview_done - animation_done).as_micros(),
            (exact_done - preview_done).as_micros(),
            (verified - exact_done).as_micros(),
        );
        eprintln!(
            "palette {}: {} bytes, {} ms",
            colours.len(),
            bytes.len(),
            started.elapsed().as_millis()
        );
    }
    Ok(Some(bytes))
}

/// Two independently mapped large canvases may code side by side only while one mapped
/// animation is at most 128 MiB. Longer animations retain the sequential early exit.
pub(crate) fn palette_batch_width(canvas_pixels: u64, frames: usize) -> usize {
    let mapped_bytes = canvas_pixels
        .saturating_mul(frames as u64)
        .saturating_mul(4);
    if cfg!(feature = "parallel")
        && (canvas_pixels >= 500_000 || (canvas_pixels > 40_000 && frames >= 16))
        && mapped_bytes <= 128 << 20
    {
        2
    } else {
        1
    }
}

/// Map each source interval to the one output picture covering that whole interval.
/// Merged holds are safe to expand; a change inside a source frame needs a different repair.
fn aligned_display_frames(source: &Animation, output: &Animation) -> Option<Vec<usize>> {
    if output.canvas() != source.canvas() || output.repeat() != source.repeat() {
        return None;
    }
    let mut indices = Vec::with_capacity(source.frame_count());
    let mut shown = 0;
    let mut shown_end = u64::from(output.frame(0)?.1.centiseconds());
    let mut time = 0u64;
    for frame in 0..source.frame_count() {
        while shown_end <= time {
            shown += 1;
            shown_end += u64::from(output.frame(shown)?.1.centiseconds());
        }
        time += u64::from(source.frame(frame)?.1.centiseconds());
        if shown_end < time {
            return None;
        }
        indices.push(shown);
    }
    (shown + 1 == output.frame_count() && shown_end == time).then_some(indices)
}

fn mix_display_frames(
    source: &Animation,
    low: &Animation,
    high: &Animation,
    replace: &[usize],
) -> Option<Animation> {
    if replace.iter().any(|&frame| frame >= source.frame_count()) {
        return None;
    }
    let low_frames = aligned_display_frames(source, low)?;
    let high_frames = aligned_display_frames(source, high)?;
    let (width, height) = source.canvas();
    let mut builder = Animation::builder(width, height).repeat(source.repeat());
    for frame in 0..source.frame_count() {
        let (_, delay) = source.frame(frame)?;
        let pixels = if replace.contains(&frame) {
            high.frame(high_frames[frame])?.0
        } else {
            low.frame(low_frames[frame])?.0
        };
        builder.push_pixels(pixels.to_vec(), delay).ok()?;
    }
    builder.finish_with_cycle(Some(source)).ok()
}

/// The sampled ruler can miss a short bad frame. Compact clips already expose frame
/// feedback for adaptive coding; check their final winner even without score headroom.
/// A rejected winner must be retired before a larger repaired file can replace it.
fn repair_compact_winner(
    source: &Animation,
    options: &Options<'_>,
    judge: &dyn Judge,
    lossy: &mut Lossy,
) -> Result<bool, Error> {
    let (w, h) = source.canvas();
    let pixels = u64::from(w) * u64::from(h) * source.frame_count() as u64;
    if pixels > 100_000
        || !(3..=16).contains(&source.frame_count())
        || !judge.supports_frame_feedback()
    {
        return Ok(false);
    }
    let Some(winner) = &lossy.ledger.winner else {
        return Ok(false);
    };
    let Verdict::Scored {
        target,
        worst_allowance,
        ..
    } = winner.verdict
    else {
        return Ok(false);
    };
    let minimum = target - worst_allowance;
    let Some(below) = judge
        .frames_below(&winner.bytes, minimum, None)
        .map_err(Error::Judge)?
    else {
        return Ok(false);
    };
    if below.is_empty() {
        return Ok(false);
    }
    let rejected = lossy.ledger.winner.take().expect("checked winner");
    // The old winner may already have cancelled Exact. The caller retries that
    // independent fallback after both branches join, without the stale byte ceiling.
    if options.stop.is_some_and(|stop| stop.should_stop()) {
        lossy.stopped = true;
        return Ok(true);
    }
    // Retain complete, already-judged files whose every displayed frame is sound.
    // Recombining their colours can widen tables, so try nearby ordinary RD files
    // before falling back to original-pixel replacement.
    for higher in std::mem::take(&mut lossy.alternatives) {
        if higher.bytes == rejected.bytes {
            continue;
        }
        if options.stop.is_some_and(|stop| stop.should_stop()) {
            lossy.stopped = true;
            return Ok(true);
        }
        if judge
            .frames_below(&higher.bytes, minimum, None)
            .map_err(Error::Judge)?
            .is_some_and(|bad| bad.is_empty())
        {
            lossy.ledger.keep_kept(higher, false);
        }
    }
    compact_quality_probes(source, options, judge, minimum, lossy)?;
    if lossy.ledger.winner.is_some() {
        return Ok(true);
    }
    let Ok(low) = Animation::decode(&rejected.bytes, crate::DecodeLimits::default()) else {
        return Ok(true);
    };
    let settings = exact::Settings::new(options.compat, options.stop);
    let Some(mixed) = mix_display_frames(source, &low, source, &below) else {
        return Ok(true);
    };
    let bytes = match exact::encode(&mixed, &options.blocks, &settings) {
        Ok(bytes) => bytes,
        Err(exact::Failure::Unrepresentable { .. }) => return Ok(true),
        Err(exact::Failure::Stopped) => {
            lossy.stopped = true;
            return Ok(true);
        }
        Err(exact::Failure::Internal(what)) => return Err(Error::Internal(what)),
    };
    lossy.encodes += 1;
    verify::check(&bytes, &mixed, &options.blocks).map_err(Error::Internal)?;
    let verdict = judge.assess(&bytes).map_err(Error::Judge)?;
    lossy.ledger.judged += 1;
    if verdict.passes()
        && judge
            .frames_below(&bytes, minimum, None)
            .map_err(Error::Judge)?
            .is_some_and(|bad| bad.is_empty())
    {
        lossy.ledger.keep(bytes, verdict, false);
    }
    Ok(true)
}

/// Only a rejected compact winner reaches this bounded local search. The ordinary
/// sampled fit cannot see its low frame, so assess three neighbouring lambdas and
/// require complete feedback on each passing file. Never assume quality is monotone.
fn compact_quality_probes(
    source: &Animation,
    options: &Options<'_>,
    judge: &dyn Judge,
    minimum: f64,
    lossy: &mut Lossy,
) -> Result<(), Error> {
    let Some(pass) = lossy.ledger.lowest_passing() else {
        return Ok(());
    };
    let mut ks = Vec::new();
    for offset in [1, 3, 6] {
        let k = i32::from(LambdaIndex::clamped(pass.k + offset).0);
        if !ks.contains(&k) && !lossy.ledger.points.iter().any(|point| point.k == k) {
            ks.push(k);
        }
    }
    if ks.is_empty() {
        return Ok(());
    }
    if options.stop.is_some_and(|stop| stop.should_stop()) {
        lossy.stopped = true;
        return Ok(());
    }
    // Rebuild only this at-most-100,000-pixel analysis after the ordinary search
    // has dropped its own. The existing analysis/probe memory reserve still bounds it.
    let analysis = Analysis::for_effort(source, options.effort);
    let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
    let Some(prepared) = Prepared::new(&analysis, &tree, plan::search_for(options.effort).k) else {
        return Ok(());
    };
    let job = Job {
        selected_error: false,
        source,
        analysis: &analysis,
        tree: Some(&tree),
        prepared: &prepared,
        blocks: &options.blocks,
        compat: options.compat,
        effort: options.effort,
        stop: options.stop,
    };
    let known = Vec::new();
    let tasks: Vec<Box<dyn FnOnce() -> Result<Probe, Error> + Send + '_>> = ks
        .into_iter()
        .map(|k| {
            let job = &job;
            let known = &known;
            Box::new(move || probe(job, judge, k, known))
                as Box<dyn FnOnce() -> Result<Probe, Error> + Send + '_>
        })
        .collect();
    for result in run_all(tasks) {
        match result {
            Ok(probe) => {
                lossy.encodes += 1;
                if probe.verdict.passes()
                    && judge
                        .frames_below(&probe.bytes, minimum, None)
                        .map_err(Error::Judge)?
                        .is_some_and(|bad| bad.is_empty())
                {
                    lossy.ledger.keep_with_moments(
                        probe.bytes,
                        probe.verdict,
                        probe.judged,
                        probe.moments,
                    );
                } else {
                    lossy.ledger.judged += u32::from(probe.judged);
                }
            }
            Err(Error::Stopped) => lossy.stopped = true,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

impl State {
    /// Fit lambda separately for a narrower global palette. Its points must never enter the
    /// ordinary palette's score curve. Three rounds bound the extra work; only a smaller file
    /// passing the same byte judge can displace the existing winner.
    fn reduced_palette_candidate(
        &mut self,
        job: &Job<'_>,
        tree: &PaletteTree,
        judge: &dyn Judge,
        early: &mut Option<(usize, State)>,
    ) -> Result<bool, Error> {
        if !indexed_palette_rd(job) {
            return Ok(false);
        }
        let anchor = self.ledger.lowest_passing().or_else(|| {
            self.ledger
                .points
                .iter()
                .filter(|p| p.scores.is_some())
                .max_by_key(|p| p.k)
                .copied()
        });
        let (Some(anchor), Some((target, _))) = (anchor, self.ledger.target) else {
            return Ok(false);
        };
        let (cut, offset) = if target <= 68.0 {
            (15, 16)
        } else if target <= 82.0 {
            (31, 8)
        } else {
            (63, 4)
        };
        if job.stop.is_some_and(|stop| stop.should_stop()) {
            self.stopped = true;
            return Ok(false);
        }
        let Some(prepared) = Prepared::with_cut(job.analysis, tree, job.prepared.k, cut) else {
            return Ok(false);
        };
        let reduced_job = Job {
            selected_error: false,
            prepared: &prepared,
            ..*job
        };
        let resumed = early.as_ref().is_some_and(|(old_cut, state)| {
            *old_cut == cut
                && state.ledger.cap == self.ledger.cap
                && state.ledger.target == self.ledger.target
        });
        let mut reduced = if resumed {
            early.take().expect("matching opening").1
        } else {
            State {
                ledger: Ledger::new(self.ledger.cap),
                tried: Vec::new(),
                known: Vec::new(),
                frame_probes: None,
                encodes: 0,
                stopped: false,
            }
        };
        reduced.known = self.known.clone();
        let known_before = reduced.known.len();
        let prior = self.ledger.aim().unwrap_or(anchor.k) + offset;
        let max = i32::from(LambdaIndex::MAX.0);
        let opening = vec![prior - 2, prior, prior + 2];
        let scout_k = (prior + if cut == 15 { 1 } else { -1 }).clamp(0, max);
        #[cfg(feature = "parallel")]
        let scout = !resumed
            && rayon::current_num_threads() >= 4
            && opening.iter().all(|&k| k.clamp(0, max) != scout_k);
        #[cfg(not(feature = "parallel"))]
        let scout = false;
        // Encode one inner gap while the ordinary opening probes are running.
        // Keep it unjudged and outside the curve until that exact singleton is
        // requested. A miss costs at most one encode, without an extra judge call.
        let mut deferred = if resumed {
            None
        } else if scout {
            let (first, encoded) = run_both(
                || reduced.round(&reduced_job, judge, opening, max),
                || encode_probe(&reduced_job, scout_k),
            );
            reduced.encodes += u32::from(encoded.is_ok());
            first?;
            Some(encoded)
        } else {
            reduced.round(&reduced_job, judge, opening, max)?;
            None
        };
        for number in 2..=3 {
            if reduced.stopped {
                break;
            }
            match next_round(&reduced.ledger, &reduced.tried, max, number) {
                Next::Done => break,
                Next::Probe(ks) => {
                    if ks == [scout_k] && deferred.is_some() {
                        reduced.accept_deferred(
                            scout_k,
                            deferred.take().expect("checked above"),
                            judge,
                        )?;
                    } else {
                        reduced.round(&reduced_job, judge, ks, max)?;
                    }
                }
            }
        }
        self.encodes += reduced.encodes;
        self.ledger.judged += reduced.ledger.judged;
        self.known
            .extend(reduced.known.into_iter().skip(known_before));
        self.stopped |= reduced.stopped;
        let narrower = reduced
            .ledger
            .winner
            .as_ref()
            .is_some_and(|w| w.bytes.len() as u64 * 100 <= anchor.len as u64 * 95);
        if let Some(winner) = reduced.ledger.winner {
            self.ledger.keep_kept(winner, false);
        }
        if let Some(near) = reduced.ledger.near {
            self.ledger.keep_kept(near, false);
        }
        if let Some(size) = reduced.ledger.over_cap {
            if self.ledger.over_cap.is_none_or(|old| size < old) {
                self.ledger.over_cap = Some(size);
            }
        }
        Ok(narrower)
    }

    /// A completed speculative encode becomes a probe only when requested.
    /// Its encode count was already charged when it completed.
    fn accept_deferred(
        &mut self,
        k: i32,
        encoded: Result<EncodedProbe, Error>,
        judge: &dyn Judge,
    ) -> Result<(), Error> {
        self.tried.push(k);
        match encoded.and_then(|encoded| encoded.assess(judge, &self.known)) {
            Ok(probe) => {
                self.known.push((fingerprint(&probe.bytes), probe.verdict));
                self.ledger.record(probe);
            }
            Err(Error::Stopped) => self.stopped = true,
            Err(error) => return Err(error),
        }
        Ok(())
    }

    /// Try a small all-local-table sweep from a passing bracket. Fast may also try
    /// one local encode when its global-table search tops out just below the target.
    fn frame_local_candidate(&mut self, job: &Job<'_>, judge: &dyn Judge) -> Result<(), Error> {
        let canvas_pixels = job.analysis.width * job.analysis.height;
        let frames = job.source.frame_count();
        let colours = job.prepared.palette.colours.len();
        let mut ks = if let Some(winner) = self.ledger.winner.as_ref() {
            if !frame_local_polishable(
                canvas_pixels,
                frames,
                colours,
                &winner.bytes,
                winner.verdict,
            ) {
                return Ok(());
            }
            let Some(anchor) = self.ledger.lowest_passing() else {
                return Ok(());
            };
            // A rich/high-target curve can have a passing local-table island well below the
            // ordinary bracket; the shorter middle-target sweep covers the nearby turn.
            let high_target =
                matches!(winner.verdict, Verdict::Scored { target, .. } if target >= 88.0);
            if high_target {
                vec![
                    (anchor.k - 7).max(0),
                    (anchor.k - 4).max(0),
                    (anchor.k - 1).max(0),
                    anchor.k,
                ]
            } else if winner.bytes[10] & 0x80 == 0 || winner.bytes[10] & 7 < 6 {
                vec![
                    (anchor.k - 6).max(0),
                    (anchor.k - 4).max(0),
                    (anchor.k - 1).max(0),
                    anchor.k,
                ]
            } else {
                vec![(anchor.k - 4).max(0), (anchor.k - 1).max(0), anchor.k]
            }
        } else {
            let top = i32::from(LambdaIndex::MAX.0);
            let near_ceiling = self.ledger.target.is_some_and(|(target, allowance)| {
                target >= 82.0
                    && self.ledger.points.iter().any(|p| {
                        p.k == top
                            && !p.passed
                            && p.scores.is_some_and(|(mean, worst)| {
                                mean >= target - 1.0 && worst >= target - allowance
                            })
                    })
            });
            if job.effort != crate::Effort::Fast
                || !frame_local_shape(canvas_pixels, frames, colours)
                || !near_ceiling
            {
                return Ok(());
            }
            vec![top]
        };
        ks.dedup();
        let tasks: Vec<LocalEncodeTask<'_>> = ks
            .iter()
            .map(|&k| {
                Box::new(move || plan::encode_local(job, LambdaIndex::clamped(k)))
                    as LocalEncodeTask<'_>
            })
            .collect();
        for (k, result) in ks.into_iter().zip(run_all(tasks)) {
            let encoded = match result {
                Ok(Some(encoded)) => encoded,
                Ok(None) => continue,
                Err(Failure::Stopped) => {
                    self.stopped = true;
                    break;
                }
                Err(Failure::Internal(what)) => return Err(Error::Internal(what)),
            };
            self.encodes += 1;
            if self
                .ledger
                .winner
                .as_ref()
                .is_some_and(|winner| encoded.bytes.len() >= winner.bytes.len())
            {
                continue;
            }
            verify::check_lossy(&encoded.bytes, job.source, job.blocks, &encoded.moments)
                .map_err(Error::Internal)?;
            let print = fingerprint(&encoded.bytes);
            let (verdict, judged) = match self.known.iter().find(|(seen, _)| *seen == print) {
                Some((_, verdict)) => (*verdict, false),
                None => (judge.assess(&encoded.bytes).map_err(Error::Judge)?, true),
            };
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!(
                    "frame-local lambda {k}: {} bytes, {verdict:?}",
                    encoded.bytes.len()
                );
            }
            self.known.push((print, verdict));
            self.ledger.keep(encoded.bytes, verdict, judged);
        }
        Ok(())
    }

    /// Overlap the fixed palette ladder with RD. A speculative byte ceiling
    /// must be replayed if it excludes files the final ceiling would allow.
    #[inline(never)]
    fn indexed_refinement(
        &mut self,
        job: &Job<'_>,
        tree: &PaletteTree,
        judge: &dyn Judge,
        exact_beside: bool,
        opening: &mut Option<(usize, State)>,
    ) -> Result<Option<PaletteSpeculation>, Error> {
        if self.stopped {
            return Ok(None);
        }
        let max = i32::from(LambdaIndex::MAX.0);
        let overlap_reduced = self.ledger.winner.is_some();
        #[cfg(feature = "parallel")]
        let projected_cap = (!overlap_reduced
            && job.effort == crate::Effort::Normal
            && rayon::current_num_threads() >= 8)
            .then(|| self.ledger.indexed_opening_misses())
            .flatten()
            .map(|(_, high)| high.len.saturating_add(high.len / 10));
        #[cfg(not(feature = "parallel"))]
        let projected_cap: Option<usize> = None;
        if !overlap_reduced
            && projected_cap.is_none()
            && self.reduced_palette_candidate(job, tree, judge, opening)?
        {
            return Ok(None);
        }
        if self.stopped {
            return Ok(None);
        }
        let winner_cap = self
            .ledger
            .winner
            .as_ref()
            .map(|winner| winner.bytes.len().saturating_sub(1));
        let Some(palette_cap) = projected_cap.or(winner_cap) else {
            self.more_rounds(job, judge, max)?;
            return Ok(None);
        };
        let first_known = self.known.len();
        let mut palette = State {
            ledger: Ledger::new(Some(
                self.ledger
                    .cap
                    .map_or(palette_cap, |cap| cap.min(palette_cap)),
            )),
            tried: Vec::new(),
            known: self.known.clone(),
            frame_probes: None,
            encodes: 0,
            stopped: false,
        };
        if std::env::var_os("TINYGIF_TRACE").is_some() {
            eprintln!("stable palette beside bounded indexed RD refinement");
        }
        let (rd, mapped) = run_both(
            || {
                if (overlap_reduced || projected_cap.is_some())
                    && self.reduced_palette_candidate(job, tree, judge, opening)?
                {
                    return Ok(());
                }
                self.indexed_tail(job, judge, max)
            },
            || palette.palette_candidates(job, tree, judge, QUIET_PALETTE_CUTS, exact_beside),
        );
        rd?;
        Ok(Some((palette, first_known, mapped)))
    }

    fn indexed_tail(&mut self, job: &Job<'_>, judge: &dyn Judge, max: i32) -> Result<(), Error> {
        if job.effort != crate::Effort::Normal {
            return self.more_rounds(job, judge, max);
        }
        let Some(limit) = self.ledger.indexed_tail_limit() else {
            return self.more_rounds(job, judge, max);
        };
        let high = self.ledger.points[1];
        let high_mean = high.scores.expect("indexed tail uses scored points").0;
        if limit < f64::from(high.k) {
            return Ok(());
        }
        let frames = job.source.frame_count();
        let frame_pixels = (job.analysis.width * job.analysis.height) as u64 * frames as u64;
        let wide = wide_no_pass_step(frames, frame_pixels, self.ledger.target.map(|(t, _)| t));
        let Next::Probe(mut probes) =
            next_round_with_policy(&self.ledger, &self.tried, max, 2, wide)
        else {
            return Ok(());
        };
        let kept = probes.partition_point(|&k| f64::from(k) <= limit).max(1);
        if kept >= probes.len() {
            return self.more_rounds(job, judge, max);
        }
        probes.truncate(kept);
        let incumbent = self
            .ledger
            .winner
            .as_ref()
            .expect("indexed tail bound")
            .bytes
            .len();
        self.round(job, judge, probes, max)?;
        // A cheaper file or a reversal in the observed rate/quality curve
        // still has room for the ordinary continuation.
        if self.ledger.points[2..].iter().any(|point| {
            point.len < incumbent
                || point.len < high.len
                || point.scores.is_none_or(|(mean, _)| mean < high_mean)
        }) {
            self.more_rounds_from(job, judge, max, 3)?;
        }
        Ok(())
    }

    /// Let a passing mapped file bound an over-cap bracket before refining it.
    /// Keep its ownership separate from ordinary RD so the final merge can replay.
    #[inline(never)]
    fn cap_refinement(
        &mut self,
        job: &Job<'_>,
        tree: &PaletteTree,
        judge: &dyn Judge,
        max: i32,
        exact_beside: bool,
    ) -> Result<PaletteSpeculation, Error> {
        let first_known = self.known.len();
        let mut palette = State {
            ledger: Ledger::new(self.ledger.cap),
            tried: Vec::new(),
            known: self.known.clone(),
            frame_probes: None,
            encodes: 0,
            stopped: false,
        };
        let (mapped, next) = if cap_palette_can_bound(&self.ledger) {
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!("stable-palette cap rescue before bounded RD refinement");
            }
            (
                palette.palette_candidates(job, tree, judge, &[15, 31, 63, 127], exact_beside),
                2,
            )
        } else if self.ledger.lowest_passing().is_none() {
            // This small, at-most-T82 path uses the ordinary step. Let the first
            // refinement establish a bracket while the mapped palette is running.
            let (rd, mapped) = run_both(
                || match next_round(&self.ledger, &self.tried, max, 2) {
                    Next::Done => Ok(MAX_ROUNDS + 1),
                    Next::Probe(ks) => self.round(job, judge, ks, max).map(|()| 3),
                },
                || palette.palette_candidates(job, tree, judge, &[15, 31, 63, 127], exact_beside),
            );
            (mapped, rd?)
        } else {
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!("stable-palette cap rescue beside remaining RD rounds");
            }
            let (rd, mapped) = run_both(
                || self.more_rounds(job, judge, max),
                || palette.palette_candidates(job, tree, judge, &[15, 31, 63, 127], exact_beside),
            );
            rd?;
            return Ok((palette, first_known, mapped));
        };
        let bound = if mapped.is_ok() && !palette.stopped && cap_palette_can_bound(&self.ledger) {
            palette.ledger.winner.as_ref().map(|w| w.bytes.len())
        } else {
            None
        };
        if bound.is_some() {
            std::mem::swap(&mut self.ledger.winner, &mut palette.ledger.winner);
        }
        self.more_rounds_from(job, judge, max, next)?;
        // An equal-length RD probe cannot replace the bound (keep uses strict <).
        // Return that file to the scout unless RD found a still-smaller winner.
        if bound.is_some() && self.ledger.winner.as_ref().map(|w| w.bytes.len()) == bound {
            std::mem::swap(&mut self.ledger.winner, &mut palette.ledger.winner);
        }
        Ok((palette, first_known, mapped))
    }

    fn more_rounds(&mut self, job: &Job<'_>, judge: &dyn Judge, max: i32) -> Result<(), Error> {
        self.more_rounds_from(job, judge, max, 2)
    }

    fn more_rounds_from(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        max: i32,
        first: usize,
    ) -> Result<(), Error> {
        let (width, height) = job.source.canvas();
        let frame_pixels = u64::from(width) * u64::from(height) * job.source.frame_count() as u64;
        let wide = wide_no_pass_step(
            job.source.frame_count(),
            frame_pixels,
            self.ledger.target.map(|(target, _)| target),
        );
        for number in first..=MAX_ROUNDS {
            if self.stopped {
                break;
            }
            let next = next_round_with_policy(&self.ledger, &self.tried, max, number, wide);
            let next = if number == 2
                && job.effort == crate::Effort::Fast
                && frame_pixels >= LARGE_STEP_PIXELS
            {
                fast_opening_refinement(&self.ledger, &self.tried, next)
            } else if number == 2
                && job.effort == crate::Effort::Normal
                && frame_pixels >= LARGE_STEP_PIXELS
            {
                curved_opening_refinement(&self.ledger, &self.tried, next)
            } else {
                next
            };
            match next {
                Next::Done => break,
                Next::Probe(ks) => self.round(job, judge, ks, max)?,
            }
        }
        // On a tiny output, a percentage-based byte tolerance can hide a few bytes that
        // matter more than the cost of three parallel probes. A near-passing failure may
        // sit beside a smaller passing island even when its own bytes are larger than the
        // current winner. Keep the normal search bound for larger animations and files.
        if !self.stopped
            && job.effort != crate::Effort::Fast
            && job.source.frame_count() <= 16
            && frame_pixels <= 50_000
            && self
                .ledger
                .winner
                .as_ref()
                .is_some_and(|w| w.bytes.len() <= 1_024)
        {
            if let Some(pass) = self.ledger.lowest_passing() {
                if let (Some(fail), Some((target, allowance))) =
                    (self.ledger.failing_below(pass.k), self.ledger.target)
                {
                    if (2..=16).contains(&(pass.k - fail.k))
                        && fail.scores.is_some_and(|(mean, worst)| {
                            mean >= target - 1.0 && worst >= target - allowance - 1.0
                        })
                    {
                        self.round(
                            job,
                            judge,
                            (fail.k + 1..=(fail.k + 3).min(pass.k - 1)).collect(),
                            max,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// A percentage-sized byte plateau says little about lower passing islands
    /// on a tiny file. Scout one coarse band below the best scored failure, or
    /// halfway below an all-passing opening. Keep this final round independent
    /// of all earlier candidate choices and within the usual three-task width.
    fn tiny_plateau_candidate(
        &mut self,
        job: &Job<'_>,
        tree: &PaletteTree,
        judge: &dyn Judge,
        frame_pixels: u64,
        max: i32,
    ) -> Result<(), Error> {
        let Some(winner) = self.ledger.winner.as_ref() else {
            return Ok(());
        };
        let winner_len = winner.bytes.len();
        if job.source.frame_count() > 16 || frame_pixels > 50_000 || winner_len > 1_024 {
            return Ok(());
        }
        let Some(pass) = self.ledger.lowest_passing() else {
            return Ok(());
        };
        if job.effort == crate::Effort::Fast {
            return self.fast_plateau_probe(job, tree, judge, pass, winner_len);
        }
        let Some((target, allowance)) = self.ledger.target else {
            return Ok(());
        };
        let nearest = self
            .ledger
            .points
            .iter()
            .filter(|p| !p.passed && p.k < pass.k)
            .filter_map(|p| {
                p.scores
                    .map(|(mean, worst)| (p.k, (mean - target).min(worst - (target - allowance))))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let anchor = match nearest {
            // The ordinary near-miss scout already checks adjacent indices.
            Some((_, margin)) if margin >= -1.0 => return Ok(()),
            Some((k, _)) => k,
            None if self.ledger.failing_below(pass.k).is_none() => pass.k / 2,
            None => return Ok(()),
        };
        let upper = anchor / 4 * 4;
        self.round(job, judge, vec![upper, upper - 4, upper - 8], max)
    }

    /// On a compact Fast plateau, try one deeper parse below the first passing index.
    fn fast_plateau_probe(
        &mut self,
        job: &Job<'_>,
        tree: &PaletteTree,
        judge: &dyn Judge,
        pass: Point,
        winner_len: usize,
    ) -> Result<(), Error> {
        let Some((target, _)) = self.ledger.target else {
            return Ok(());
        };
        let plateau = self.ledger.next_passing_above(pass).is_some()
            && self
                .ledger
                .points
                .iter()
                .filter(|p| p.passed)
                .all(|p| p.len.saturating_sub(winner_len) * 100 <= winner_len);
        if job.source.frame_count() < 2 || target > 82.0 || !plateau {
            return Ok(());
        }
        let k = if self.ledger.failing_below(pass.k).is_some() {
            let Some(aim) = self.ledger.estimate_index(0.0) else {
                return Ok(());
            };
            (aim.floor() as i32).div_euclid(4) * 4
        } else {
            pass.k - 12
        };
        if !(0..pass.k).contains(&k) {
            return Ok(());
        }
        let effort = crate::Effort::Normal;
        let Some(prepared) = Prepared::new(job.analysis, tree, plan::search_for(effort).k) else {
            return Ok(());
        };
        let probe_job = Job {
            selected_error: false,
            prepared: &prepared,
            effort,
            ..*job
        };
        let encoded = match encode_probe(&probe_job, k) {
            Ok(encoded) => encoded,
            Err(Error::Stopped) => {
                self.stopped = true;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        self.encodes += 1;
        if encoded.bytes.len() < winner_len {
            let probe = encoded.assess(judge, &self.known)?;
            self.ledger.keep_with_moments(
                probe.bytes,
                probe.verdict,
                probe.judged,
                probe.moments,
            );
        }
        Ok(())
    }

    /// A compact animation may have only one or two frames that need the higher λ. Recode a
    /// probe about one octave lower with those frames borrowed from the passing winner. The
    /// judge's frame feedback is advisory: the recomposed file must still pass the normal gate, and
    /// every displayed source frame must clear the same minimum before it can win.
    fn frame_adaptive_candidate(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        frame_pixels: u64,
    ) -> Result<(), Error> {
        if job.effort == crate::Effort::Fast
            || !judge.supports_frame_feedback()
            || frame_pixels > 100_000
            || !(3..=16).contains(&job.source.frame_count())
        {
            return Ok(());
        }
        let Some((target, allowance)) = self.ledger.target else {
            return Ok(());
        };
        let Some(winner) = self.ledger.winner.as_ref() else {
            return Ok(());
        };
        let Verdict::Scored { mean, .. } = winner.verdict else {
            return Ok(());
        };
        if mean < target + 4.0 {
            return Ok(());
        }
        let Some(pass) = self.ledger.lowest_passing() else {
            return Ok(());
        };
        let low_k = pass.k - 15;
        if low_k < 0 {
            return Ok(());
        }
        let high_bytes = winner.bytes.clone();
        let low = match plan::encode(job, LambdaIndex::clamped(low_k)) {
            Ok(encoded) => encoded,
            Err(Failure::Stopped) => {
                self.stopped = true;
                return Ok(());
            }
            Err(Failure::Internal(what)) => return Err(Error::Internal(what)),
        };
        self.encodes += 1;
        if low.bytes.len() >= high_bytes.len() {
            return Ok(());
        }
        verify::check_lossy(&low.bytes, job.source, job.blocks, &low.moments)
            .map_err(Error::Internal)?;
        let Some(below) = judge
            .frames_below(&low.bytes, target - allowance, None)
            .map_err(Error::Judge)?
        else {
            return Ok(());
        };
        if below.len() > 3 {
            return Ok(());
        }
        if below.is_empty() {
            let verdict = judge.assess(&low.bytes).map_err(Error::Judge)?;
            self.ledger.keep(low.bytes, verdict, true);
            return Ok(());
        }
        if !judge
            .frames_below(&high_bytes, target - allowance, Some(&below))
            .map_err(Error::Judge)?
            .is_some_and(|still_below| still_below.is_empty())
        {
            return Ok(());
        }
        let low_animation = match Animation::decode(&low.bytes, crate::DecodeLimits::default()) {
            Ok(animation) => animation,
            Err(_) => return Ok(()),
        };
        let high_animation = match Animation::decode(&high_bytes, crate::DecodeLimits::default()) {
            Ok(animation) => animation,
            Err(_) => return Ok(()),
        };
        let Some(mixed) = mix_display_frames(job.source, &low_animation, &high_animation, &below)
        else {
            return Ok(());
        };
        if judge.rejects_exact_preview(&mixed) {
            return Ok(());
        }
        let limit = self.ledger.cap.map_or(high_bytes.len(), |cap| {
            high_bytes.len().min(cap.saturating_add(1))
        });
        let settings = exact::Settings::new(job.compat, job.stop);
        let bytes = match exact::encode_smaller_than(&mixed, job.blocks, &settings, limit) {
            Ok(Some(bytes)) => bytes,
            Ok(None) | Err(exact::Failure::Unrepresentable { .. }) => return Ok(()),
            Err(exact::Failure::Stopped) => {
                self.stopped = true;
                return Ok(());
            }
            Err(exact::Failure::Internal(what)) => return Err(Error::Internal(what)),
        };
        self.encodes += 1;
        verify::check(&bytes, &mixed, job.blocks).map_err(Error::Internal)?;
        let verdict = judge.assess(&bytes).map_err(Error::Judge)?;
        if std::env::var_os("TINYGIF_TRACE").is_some() {
            eprintln!(
                "frame-adaptive {low_k} + {:?}: {} bytes, {verdict:?}",
                below.iter().map(|frame| frame + 1).collect::<Vec<_>>(),
                bytes.len()
            );
        }
        let saved = verdict.passes()
            && self.ledger.fits(bytes.len())
            && bytes.len().saturating_mul(100) <= high_bytes.len().saturating_mul(99);
        self.ledger.keep(bytes, verdict, true);
        let headroom = self.ledger.winner.as_ref().is_some_and(
            |winner| matches!(winner.verdict, Verdict::Scored { mean, .. } if mean >= target + 4.0),
        );
        if saved && headroom && !self.stopped {
            self.deeper_frame_adaptive_candidate(
                job,
                judge,
                pass.k,
                target - allowance,
                &high_bytes,
            )?;
        }
        Ok(())
    }

    /// When the first mixed file saved at least 1%, look one small step lower. Nearby higher
    /// probes need not pass as whole files: each may still supply some individually sound frames.
    /// Give each damaged frame the first such source, falling back to the known passing file.
    fn deeper_frame_adaptive_candidate(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        pass_k: i32,
        minimum: f64,
        passing_bytes: &[u8],
    ) -> Result<(), Error> {
        let low_k = pass_k - 21;
        if low_k < 0 {
            return Ok(());
        }
        let encode = |k: i32| -> Result<plan::Encoded, Error> {
            plan::encode(job, LambdaIndex::clamped(k)).map_err(|failure| match failure {
                Failure::Stopped => Error::Stopped,
                Failure::Internal(what) => Error::Internal(what),
            })
        };
        let low = match encode(low_k) {
            Ok(low) => low,
            Err(Error::Stopped) => {
                self.stopped = true;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        self.encodes += 1;
        let current_len = self.ledger.winner.as_ref().unwrap().bytes.len();
        if low.bytes.len() >= current_len {
            return Ok(());
        }
        verify::check_lossy(&low.bytes, job.source, job.blocks, &low.moments)
            .map_err(Error::Internal)?;
        let Some(mut remaining) = judge
            .frames_below(&low.bytes, minimum, None)
            .map_err(Error::Judge)?
        else {
            return Ok(());
        };
        if remaining.len() > 3 {
            return Ok(());
        }
        if remaining.is_empty() {
            let verdict = judge.assess(&low.bytes).map_err(Error::Judge)?;
            self.ledger.keep(low.bytes, verdict, true);
            return Ok(());
        }
        let mut mixed = match Animation::decode(&low.bytes, crate::DecodeLimits::default()) {
            Ok(animation) => animation,
            Err(_) => return Ok(()),
        };
        let original_repairs = remaining.clone();
        for k in [pass_k - 2, pass_k - 1] {
            if remaining.is_empty() {
                break;
            }
            let cached = self.frame_probes.as_ref().and_then(|cache| {
                cache
                    .iter()
                    .find(|(index, _)| *index == k)
                    .map(|(_, bytes)| bytes.clone())
            });
            let higher_bytes = match cached {
                Some(bytes) => {
                    if std::env::var_os("TINYGIF_TRACE").is_some() {
                        eprintln!("frame-adaptive reused lambda {k}");
                    }
                    bytes
                }
                None => {
                    let higher = match encode(k) {
                        Ok(higher) => higher,
                        Err(Error::Stopped) => {
                            self.stopped = true;
                            return Ok(());
                        }
                        Err(error) => return Err(error),
                    };
                    self.encodes += 1;
                    verify::check_lossy(&higher.bytes, job.source, job.blocks, &higher.moments)
                        .map_err(Error::Internal)?;
                    higher.bytes
                }
            };
            let Some(still_bad) = judge
                .frames_below(&higher_bytes, minimum, Some(&remaining))
                .map_err(Error::Judge)?
            else {
                return Ok(());
            };
            let sound: Vec<usize> = remaining
                .iter()
                .copied()
                .filter(|frame| !still_bad.contains(frame))
                .collect();
            if !sound.is_empty() {
                let higher = match Animation::decode(&higher_bytes, crate::DecodeLimits::default())
                {
                    Ok(animation) => animation,
                    Err(_) => return Ok(()),
                };
                let Some(next) = mix_display_frames(job.source, &mixed, &higher, &sound) else {
                    return Ok(());
                };
                mixed = next;
            }
            remaining = still_bad;
        }
        if !remaining.is_empty() {
            if !judge
                .frames_below(passing_bytes, minimum, Some(&remaining))
                .map_err(Error::Judge)?
                .is_some_and(|bad| bad.is_empty())
            {
                return Ok(());
            }
            let passing = match Animation::decode(passing_bytes, crate::DecodeLimits::default()) {
                Ok(animation) => animation,
                Err(_) => return Ok(()),
            };
            let Some(next) = mix_display_frames(job.source, &mixed, &passing, &remaining) else {
                return Ok(());
            };
            mixed = next;
        }
        if judge.rejects_exact_preview(&mixed) {
            return Ok(());
        }
        let limit = self
            .ledger
            .cap
            .map_or(current_len, |cap| current_len.min(cap.saturating_add(1)));
        let settings = exact::Settings::new(job.compat, job.stop);
        let bytes = match exact::encode_smaller_than(&mixed, job.blocks, &settings, limit) {
            Ok(Some(bytes)) => bytes,
            Ok(None) | Err(exact::Failure::Unrepresentable { .. }) => return Ok(()),
            Err(exact::Failure::Stopped) => {
                self.stopped = true;
                return Ok(());
            }
            Err(exact::Failure::Internal(what)) => return Err(Error::Internal(what)),
        };
        self.encodes += 1;
        verify::check(&bytes, &mixed, job.blocks).map_err(Error::Internal)?;
        if !judge
            .frames_below(&bytes, minimum, None)
            .map_err(Error::Judge)?
            .is_some_and(|bad| bad.is_empty())
        {
            return Ok(());
        }
        let verdict = judge.assess(&bytes).map_err(Error::Judge)?;
        if std::env::var_os("TINYGIF_TRACE").is_some() {
            eprintln!(
                "frame-adaptive deep {low_k} + {:?}: {} bytes, {verdict:?}",
                original_repairs
                    .iter()
                    .map(|frame| frame + 1)
                    .collect::<Vec<_>>(),
                bytes.len()
            );
        }
        self.ledger.keep(bytes, verdict, true);
        Ok(())
    }

    fn temporal_candidate(&mut self, job: &Job<'_>, judge: &dyn Judge) -> Result<(), Error> {
        let started = crate::clock::Instant::now();
        let Some(mapped) = temporal::stable_runs(job.source, job.analysis)? else {
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!("temporal stable runs: no mapped changes");
            }
            return Ok(());
        };
        if judge.rejects_exact_preview(&mapped) {
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!(
                    "temporal stable runs: rejected in {} ms",
                    started.elapsed().as_millis()
                );
            }
            return Ok(());
        }
        let mapped_analysis = Analysis::for_effort(&mapped, job.effort);
        let tree = PaletteTree::new(&mapped_analysis, crate::palette::MAX_PALETTE);
        let k = crate::plan::search_for(job.effort).k;
        let Some(prepared) = Prepared::new(&mapped_analysis, &tree, k) else {
            return Ok(());
        };
        let mapped_job = Job {
            selected_error: false,
            source: &mapped,
            analysis: &mapped_analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: job.blocks,
            compat: job.compat,
            effort: job.effort,
            stop: job.stop,
        };
        let base = self
            .ledger
            .lowest_passing()
            .map_or_else(|| prior_index(judge.target_hint()), |point| point.k);
        let mut passed = false;
        let mut near = false;
        let mut tried = Vec::new();
        let accept_temporal = |state: &mut State,
                               passed: &mut bool,
                               near: &mut bool,
                               offset: i32,
                               index: LambdaIndex,
                               candidate: Probe|
         -> Result<(), Error> {
            state.encodes += 1;
            *passed |= candidate.verdict.passes();
            if offset >= 0 {
                *near |= temporal_near_miss(candidate.verdict);
            }
            if std::env::var_os("TINYGIF_TRACE").is_some() {
                eprintln!(
                    "temporal stable runs k={}: {} bytes, passes={} in {} ms",
                    index.0,
                    candidate.bytes.len(),
                    candidate.verdict.passes(),
                    started.elapsed().as_millis()
                );
            }
            state
                .known
                .push((fingerprint(&candidate.bytes), candidate.verdict));
            let len = candidate.bytes.len();
            let would_keep = if candidate.verdict.passes() {
                state.ledger.fits(len)
                    && state
                        .ledger
                        .winner
                        .as_ref()
                        .is_none_or(|w| len < w.bytes.len())
            } else {
                state.ledger.fits(len)
                    && state
                        .ledger
                        .near
                        .as_ref()
                        .is_none_or(|n| len < n.bytes.len())
            };
            if would_keep {
                if let Some(moments) = candidate.moments.as_deref() {
                    verify::check_lossy(&candidate.bytes, &mapped, job.blocks, moments)
                        .map_err(Error::Internal)?;
                }
            }
            state
                .ledger
                .keep(candidate.bytes, candidate.verdict, candidate.judged);
            Ok(())
        };

        // The opening three offsets [-24, -12, 0] have no early exit between them;
        // run them in parallel under `parallel` and consume results in deterministic order.
        let mut opening = Vec::with_capacity(3);
        for offset in [-24, -12, 0] {
            let index = LambdaIndex::clamped(base + offset);
            if !tried.contains(&index.0) {
                tried.push(index.0);
                opening.push((offset, index));
            }
        }
        let opening_results = {
            let known_snapshot = &self.known;
            let opening_tasks: Vec<Box<dyn FnOnce() -> Result<Probe, Error> + Send + '_>> =
                opening
                    .iter()
                    .map(|&(_, index)| {
                        let mapped_job = &mapped_job;
                        Box::new(move || {
                            probe(mapped_job, judge, i32::from(index.0), known_snapshot)
                        })
                            as Box<dyn FnOnce() -> Result<Probe, Error> + Send + '_>
                    })
                    .collect();
            run_all(opening_tasks)
        };
        for ((offset, index), result) in opening.into_iter().zip(opening_results) {
            let candidate = match result {
                Ok(candidate) => candidate,
                Err(Error::Stopped) => {
                    self.stopped = true;
                    break;
                }
                Err(error) => return Err(error),
            };
            accept_temporal(self, &mut passed, &mut near, offset, index, candidate)?;
        }
        if !self.stopped {
            for offset in [12, 24] {
                if (offset == 12 && passed) || (offset == 24 && (passed || !near)) {
                    break;
                }
                let index = LambdaIndex::clamped(base + offset);
                if tried.contains(&index.0) {
                    continue;
                }
                tried.push(index.0);
                let candidate = match probe(&mapped_job, judge, i32::from(index.0), &self.known) {
                    Ok(candidate) => candidate,
                    Err(Error::Stopped) => {
                        self.stopped = true;
                        break;
                    }
                    Err(error) => return Err(error),
                };
                accept_temporal(self, &mut passed, &mut near, offset, index, candidate)?;
            }
        }
        Ok(())
    }

    /// A stable colour mapping removes small colour fluctuations before Exact plans the
    /// timeline. The original source remains the judge's reference. Stop at the first
    /// passing palette size; the RD winner is still kept if it is smaller.
    fn palette_candidates(
        &mut self,
        job: &Job<'_>,
        tree: &PaletteTree,
        judge: &dyn Judge,
        cuts: &[usize],
        exact_beside: bool,
    ) -> Result<(), Error> {
        let mut previous = Vec::new();
        let mut passing_cut = None;
        self.ledger.palette_stop_len = None;
        let mut at = 0;
        let (canvas_width, canvas_height) = job.source.canvas();
        let canvas_pixels = u64::from(canvas_width) * u64::from(canvas_height);
        let base_width = palette_batch_width(canvas_pixels, job.source.frame_count());
        #[cfg(feature = "parallel")]
        let width = {
            let mapped_bytes = canvas_pixels
                .saturating_mul(job.source.frame_count() as u64)
                .saturating_mul(4);
            if !exact_beside && mapped_bytes <= 16 << 20 {
                base_width.max(4.min(rayon::current_num_threads()))
            } else {
                base_width
            }
        };
        #[cfg(not(feature = "parallel"))]
        let width = base_width;
        'cuts: while at < cuts.len() {
            let mut batch = Vec::with_capacity(width);
            while at < cuts.len() && batch.len() < width {
                if job.stop.is_some_and(|s| s.should_stop()) {
                    self.stopped = true;
                    break;
                }
                let cut = cuts[at];
                at += 1;
                let colours = tree.palette(cut);
                if colours.is_empty() {
                    at = cuts.len();
                    break;
                }
                if colours == previous {
                    continue;
                }
                previous = colours.clone();
                batch.push(colours);
            }
            if self.stopped {
                break;
            }
            if batch.is_empty() {
                break;
            }
            let smaller_than = self
                .ledger
                .winner
                .as_ref()
                .map(|winner| winner.bytes.len())
                .into_iter()
                .chain(self.ledger.cap.map(|cap| cap.saturating_add(1)))
                .min();
            let results = if batch.len() == 1 {
                vec![encode_palette_candidate(
                    job,
                    &batch[0],
                    judge,
                    smaller_than,
                    exact_beside,
                )]
            } else if batch.len() == 2 {
                let (first, second) = run_both(
                    || encode_palette_candidate(job, &batch[0], judge, smaller_than, exact_beside),
                    || encode_palette_candidate(job, &batch[1], judge, smaller_than, exact_beside),
                );
                vec![first, second]
            } else {
                let tasks: Vec<Box<dyn FnOnce() -> Result<Option<Vec<u8>>, Error> + Send + '_>> =
                    batch
                        .iter()
                        .map(|colours| {
                            Box::new(move || {
                                encode_palette_candidate(
                                    job,
                                    colours,
                                    judge,
                                    smaller_than,
                                    exact_beside,
                                )
                            })
                                as Box<dyn FnOnce() -> Result<Option<Vec<u8>>, Error> + Send + '_>
                        })
                        .collect();
                run_all(tasks)
            };
            self.encodes += results
                .iter()
                .filter(|result| matches!(result, Ok(Some(_))))
                .count() as u32;
            for (colours, result) in batch.iter().zip(results) {
                let bytes = match result {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => continue,
                    Err(Error::Stopped) => {
                        self.stopped = true;
                        break 'cuts;
                    }
                    Err(error) => return Err(error),
                };
                // The judge cannot make this file a smaller winner. Keep walking the palette
                // ladder: a later cut may code smaller even when this one does not.
                if self
                    .ledger
                    .winner
                    .as_ref()
                    .is_some_and(|winner| bytes.len() >= winner.bytes.len())
                {
                    continue;
                }
                let print = fingerprint(&bytes);
                let (verdict, judged) = match self.known.iter().find(|(seen, _)| *seen == print) {
                    Some((_, verdict)) => (*verdict, false),
                    None => (judge.assess(&bytes).map_err(Error::Judge)?, true),
                };
                if std::env::var_os("TINYGIF_TRACE").is_some() {
                    eprintln!("palette candidate: {} bytes, {verdict:?}", bytes.len());
                }
                self.known.push((print, verdict));
                let fits = self.ledger.fits(bytes.len());
                let len = bytes.len();
                self.ledger.keep(bytes, verdict, judged);
                if verdict.passes() && fits {
                    self.ledger.palette_stop_len = Some(len);
                    passing_cut = Some(colours.len());
                    break 'cuts;
                }
            }
        }
        // A separate gray interval fit can reach the same quality with one fewer colour.
        // Retain the ordinary winner; try only one additional mapped animation.
        if !self.stopped && job.effort != crate::Effort::Fast {
            if let Some(cut) = passing_cut.filter(|&cut| (3..=64).contains(&cut)) {
                self.gray_palette_candidate(job, judge, cut - 1, exact_beside)?;
            }
        }
        Ok(())
    }

    fn gray_palette_candidate(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        cut: usize,
        exact_beside: bool,
    ) -> Result<(), Error> {
        let Some(colours) = crate::palette::gray_palette(job.analysis, cut) else {
            return Ok(());
        };
        let Some(winner) = self.ledger.winner.as_ref() else {
            return Ok(());
        };
        let bytes = match encode_palette_candidate(
            job,
            &colours,
            judge,
            Some(winner.bytes.len()),
            exact_beside,
        ) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return Ok(()),
            Err(Error::Stopped) => {
                self.stopped = true;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        self.encodes += 1;
        let print = fingerprint(&bytes);
        let (verdict, judged) = match self.known.iter().find(|(seen, _)| *seen == print) {
            Some((_, verdict)) => (*verdict, false),
            None => (judge.assess(&bytes).map_err(Error::Judge)?, true),
        };
        if std::env::var_os("TINYGIF_TRACE").is_some() {
            eprintln!("gray palette {cut}: {} bytes, {verdict:?}", bytes.len());
        }
        self.known.push((print, verdict));
        self.ledger.keep(bytes, verdict, judged);
        Ok(())
    }

    /// Runs the probes of one round, skipping indices already tried.
    fn round(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        ks: Vec<i32>,
        max: i32,
    ) -> Result<(), Error> {
        self.round_inner::<true>(job, judge, ks, max)
    }

    fn round_inner<const REUSE: bool>(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        ks: Vec<i32>,
        max: i32,
    ) -> Result<(), Error> {
        let mut fresh: Vec<i32> = Vec::new();
        for k in ks {
            let k = k.clamp(0, max);
            if !self.tried.contains(&k) && !fresh.contains(&k) {
                fresh.push(k);
            }
        }
        self.tried.extend(&fresh);
        let known = &self.known;
        let reused = REUSE && fresh.len() > 1 && plan::lambda_independent(job);
        let results = if reused {
            match probe(job, judge, fresh[0], known) {
                Ok(first) => {
                    let mut results = Vec::with_capacity(fresh.len());
                    for &k in &fresh[1..] {
                        results.push(Ok(Probe {
                            k,
                            bytes: first.bytes.clone(),
                            verdict: first.verdict,
                            judged: false,
                            moments: None,
                        }));
                    }
                    results.insert(0, Ok(first));
                    results
                }
                Err(error) => vec![Err(error)],
            }
        } else {
            let claims = std::sync::Mutex::new(Vec::<(u64, i32)>::with_capacity(fresh.len()));
            let tasks: Vec<Box<dyn FnOnce() -> Result<RoundProbe, Error> + Send + '_>> = fresh
                .iter()
                .map(|&k| {
                    let claims = &claims;
                    Box::new(move || {
                        let encoded = encode_probe(job, k)?;
                        if !known.iter().any(|(seen, _)| *seen == encoded.print) {
                            let mut claims = claims
                                .lock()
                                .map_err(|_| Error::Internal("probe claims lock poisoned"))?;
                            if let Some((_, owner)) =
                                claims.iter().find(|(seen, _)| *seen == encoded.print)
                            {
                                return Ok(RoundProbe::Duplicate {
                                    encoded,
                                    owner: *owner,
                                });
                            }
                            claims.push((encoded.print, k));
                        }
                        encoded.assess(judge, known).map(RoundProbe::Judged)
                    })
                        as Box<dyn FnOnce() -> Result<RoundProbe, Error> + Send + '_>
                })
                .collect();
            resolve_round(run_all(tasks), judge)
        };
        for (index, result) in results.into_iter().enumerate() {
            match result {
                Ok(mut p) => {
                    self.encodes += u32::from(!reused || index == 0);
                    self.known.push((fingerprint(&p.bytes), p.verdict));
                    if let Some(cache) = &mut self.frame_probes {
                        if p.verdict.passes() {
                            if let Some(moments) = p.moments.take() {
                                verify::check_lossy(&p.bytes, job.source, job.blocks, &moments)
                                    .map_err(Error::Internal)?;
                            }
                        }
                        remember_frame_probe(cache, p.k, &p.bytes);
                    }
                    self.ledger.record(p);
                }
                Err(Error::Stopped) => self.stopped = true,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

enum Next {
    Done,
    Probe(Vec<i32>),
}

/// Fill a clipped opening hedge when the measured score curve bends near a marginal pass.
fn curved_opening_refinement(ledger: &Ledger, tried: &[i32], next: Next) -> Next {
    let Next::Probe(mut probes) = next else {
        return next;
    };
    let refine = || -> Option<i32> {
        if probes.len() != 2 || probes[1] != probes[0] + 1 {
            return None;
        }
        let pass = ledger.lowest_passing()?;
        let fail = ledger.failing_below(pass.k)?;
        let above = ledger.next_passing_above(pass)?;
        let (target, allowance) = ledger.target?;
        let (mean, _) = pass.scores?;
        if !ledger.fits(pass.len)
            || pass.k - fail.k < 8
            || probes[1] != pass.k - 1
            || mean > target + 1.0
            || ledger.has_failing_above(pass.k)
        {
            return None;
        }
        let mean_fit = ledger.fit(target, |p| p.scores.map(|s| s.0))?;
        let worst_fit = ledger.fit(target - allowance, |p| p.scores.map(|s| s.1))?;
        if worst_fit > mean_fit {
            return None;
        }
        let left = (mean - fail.scores?.0) / f64::from(pass.k - fail.k);
        let right = (above.scores?.0 - mean) / f64::from(above.k - pass.k);
        let lower = probes[0] - 1;
        (left > 0.0
            && right > 0.0
            && right < left * 0.8
            && lower > fail.k
            && !tried.contains(&lower))
        .then_some(lower)
    };
    if let Some(lower) = refine() {
        probes.insert(0, lower);
    }
    Next::Probe(probes)
}

/// A wide opening bracket with a feasible pass can spend its next probes
/// closer to the lower boundary. The ordinary search still refines the result.
fn fast_opening_refinement(ledger: &Ledger, tried: &[i32], next: Next) -> Next {
    let Next::Probe(mut probes) = next else {
        return next;
    };
    let Some(pass) = ledger.lowest_passing().filter(|p| ledger.fits(p.len)) else {
        return Next::Probe(probes);
    };
    let Some(fail) = ledger.failing_below(pass.k) else {
        return Next::Probe(probes);
    };
    let enough_headroom =
        pass.scores
            .zip(ledger.target)
            .is_some_and(|((mean, worst), (target, allowance))| {
                mean >= target + 2.0 && worst >= target - allowance + 2.0
            });
    if !enough_headroom || pass.k - fail.k < 8 || ledger.has_failing_above(pass.k) {
        return Next::Probe(probes);
    }

    if fail.scores.is_none() && probes.len() == 2 {
        let middle = (fail.k + pass.k) / 2;
        if probes[0] < middle && middle < probes[1] && !tried.contains(&middle) {
            probes[1] = middle;
        }
    } else if fail.scores.is_some() && probes.len() == 3 {
        let lower = (probes[0] - 2).max(fail.k + 1);
        if lower < probes[0] && !tried.contains(&lower) {
            probes.rotate_right(1);
            probes[0] = lower;
        }
    }
    Next::Probe(probes)
}

/// The probes of round `number` (2 or more), from what the rounds before found.
fn next_round(ledger: &Ledger, tried: &[i32], max: i32, number: usize) -> Next {
    next_round_with_policy(ledger, tried, max, number, false)
}

fn next_round_with_policy(
    ledger: &Ledger,
    tried: &[i32],
    max: i32,
    number: usize,
    wide: bool,
) -> Next {
    if number > MAX_ROUNDS {
        return Next::Done;
    }
    let fresh = |ks: Vec<i32>| -> Next {
        let mut ks: Vec<i32> = ks.into_iter().map(|k| k.clamp(0, max)).collect();
        ks.sort_unstable();
        ks.dedup();
        ks.retain(|k| !tried.contains(k));
        ks.truncate(ROUND_WIDTH);
        if ks.is_empty() {
            Next::Done
        } else {
            Next::Probe(ks)
        }
    };
    let aimed = ledger.aim();

    let Some(pass) = ledger.lowest_passing() else {
        // Nothing passed: look higher.
        if tried.contains(&max) {
            // The top of the grid failed: the target is out of reach.
            return Next::Done;
        }
        let Some(top) = ledger.highest() else {
            return Next::Done;
        };
        let a = aimed.unwrap_or(top + 12).clamp(top + 1, top + MAX_STEP);
        return if aimed.is_none() && number == 2 {
            // Without a score trend, probe feasibility. Otherwise an expensive ceiling probe
            // can flatten the fit as quality saturates, so scored probes climb locally.
            fresh(vec![max, a.min(max - 1)])
        } else {
            let step_up = if wide { LARGE_STEP_UP } else { STEP_UP };
            fresh(vec![a, a + step_up])
        };
    };

    let Some(fail) = ledger.failing_below(pass.k) else {
        // Everything passed: look lower, unless lower has stopped paying.
        if pass.k == 0 {
            return Next::Done;
        }
        if ledger.lower_is_not_smaller(pass) {
            if ledger.has_failing_above(pass.k) {
                // A local size turn cannot close the untested lower half when quality itself
                // has already reversed. Spend one bounded scout, not another broad round.
                if let Some(k) = [MAX_STEP / 4, MAX_STEP / 3, MAX_STEP / 5]
                    .into_iter()
                    .map(|step| (pass.k - step).max(0))
                    .find(|k| !tried.contains(k))
                {
                    return fresh(vec![k]);
                }
            }
            return Next::Done;
        }
        let a = aimed
            .unwrap_or(pass.k - 16)
            .clamp(pass.k - MAX_STEP, pass.k - 1);
        return fresh(vec![a, (a + pass.k) / 2]);
    };

    // A bracket: `fail` does not pass, `pass` does, and the answer is between them.
    let (lo, hi) = (fail.k, pass.k);
    if hi - lo <= 1 {
        // A larger *failed* neighbour is a byte-curve reversal. Near the bottom of the grid,
        // palette and LZW decisions can also reverse quality across just a few indices. One
        // bounded lower scout catches a smaller passing island without widening every search.
        if fail.len >= pass.len && pass.k <= 16 && number < MAX_ROUNDS {
            if let Some(k) = [3, 4, 5]
                .into_iter()
                .map(|step| (pass.k - step).max(0))
                .find(|k| *k < fail.k && !tried.contains(k))
            {
                return fresh(vec![k]);
            }
        }
        return Next::Done;
    }
    let saving = (pass.len as f64 - fail.len as f64) / pass.len as f64;
    let tolerance = if number >= LATE_ROUND {
        LATE_BRACKET_TOLERANCE
    } else {
        BRACKET_TOLERANCE
    };
    if saving <= tolerance {
        return Next::Done;
    }
    if number >= 3 && ledger.lower_is_not_smaller(pass) {
        // A larger lower-index output is not proof that all still-lower indices are larger:
        // a local-table or LZW path can switch back. Only stop if the failing side of the
        // bracket could save no more than the tolerance against the best passing file.
        // First check a higher neighbour when the turn itself is large: it may be a better
        // winner, independent of what remains in the lower bracket.
        if let Some(above) = ledger.next_passing_above(pass) {
            if above.k > pass.k + 1
                && (pass.len - above.len) as f64 / pass.len as f64 > LATE_BRACKET_TOLERANCE
            {
                return fresh(vec![pass.k + 1]);
            }
        }
        let best_len = ledger
            .winner
            .as_ref()
            .map_or(pass.len, |winner| winner.bytes.len());
        let remaining_saving = (best_len as f64 - fail.len as f64) / best_len as f64;
        if remaining_saving <= tolerance {
            return Next::Done;
        }
        // This is an exception to the usual monotone-size trend, not a new broad search.
        // Try the score fit first; if already tried, take an untried point in the bracket.
        let a = aimed.unwrap_or((lo + hi) / 2).clamp(lo + 1, hi - 1);
        for k in [a, (lo + hi) / 2, lo + 1, hi - 1] {
            if !tried.contains(&k) {
                return fresh(vec![k]);
            }
        }
        return Next::Done;
    }
    // A higher-index point or a separately judged palette can beat this passing endpoint.
    // Compare the bracket's remaining byte opportunity with that actual winner. Keep the
    // existing reversal scouts above, and do not close a known quality reversal.
    if !ledger.has_failing_above(pass.k) {
        if let Some(winner) = &ledger.winner {
            let best = winner.bytes.len();
            if best < pass.len && best > 0 {
                let remaining = (best as f64 - fail.len as f64) / best as f64;
                if remaining <= tolerance {
                    return Next::Done;
                }
            }
        }
    }
    if hi - lo <= NARROW_BRACKET {
        return fresh(vec![lo + 1, hi - 1]);
    }
    // Where the scores decide (the fail has a score and so does the line through them), the fit
    // is the guide and the probes sit on it and either side; where a floor decides, thirds.
    match aimed {
        Some(a) if fail.scores.is_some() => {
            let mut a = a.clamp(lo + 1, hi - 1);
            let full_window = lo + HEDGE + 1..=hi - HEDGE - 1;
            // In the opening bracket of an expensive search, spending the margin
            // and rounding up can put all three probes above the passing boundary.
            // Keep a full three-point window and retain the original fit on reversals.
            if wide && number == 2 && full_window.contains(&a) && !ledger.has_failing_above(hi) {
                if let Some(estimate) = ledger.estimate_index(0.0) {
                    a = (estimate.floor() as i32).clamp(*full_window.start(), a);
                }
            }
            fresh(vec![(a - HEDGE).max(lo + 1), a, (a + HEDGE).min(hi - 1)])
        }
        _ => {
            let width = hi - lo;
            fresh(vec![lo + width / 3, lo + (2 * width) / 3])
        }
    }
}

fn finish(
    source: &Animation,
    ledger: Ledger,
    exact_bytes: Option<Vec<u8>>,
    options: &Options<'_>,
    encodes: u32,
    stopped: bool,
) -> Result<Outcome, Error> {
    let cap_ok = |len: usize| options.max_bytes.is_none_or(|cap| len <= cap);
    let judged = ledger.judged;
    let exact_fit = exact_bytes.as_ref().filter(|b| cap_ok(b.len()));
    let exact_over = exact_bytes
        .as_ref()
        .filter(|b| !cap_ok(b.len()))
        .map(Vec::len);
    let outcome = |bytes: Vec<u8>, verdict: Option<Verdict>, mode: ModeUsed| Outcome {
        bytes,
        mode,
        verdict,
        encodes,
        judged,
        stopped_early: stopped,
    };
    let verify_kept = |kept: &Kept| -> Result<(), Error> {
        if let Some(moments) = kept.moments.as_deref() {
            verify::check_lossy(&kept.bytes, source, &options.blocks, moments)
                .map_err(Error::Internal)?;
        }
        Ok(())
    };
    match (ledger.winner, exact_fit) {
        (Some(w), Some(e)) if e.len() <= w.bytes.len() => {
            Ok(outcome(e.clone(), None, ModeUsed::Exact))
        }
        (Some(w), _) => {
            verify_kept(&w)?;
            Ok(outcome(w.bytes, Some(w.verdict), ModeUsed::Rd))
        }
        (None, Some(e)) => Ok(outcome(e.clone(), None, ModeUsed::Exact)),
        (None, None) => {
            if stopped && ledger.near.is_none() && exact_bytes.is_none() {
                return Err(Error::Stopped);
            }
            let smallest_passing_over_cap =
                [ledger.over_cap, exact_over].into_iter().flatten().min();
            let best = match ledger.near {
                Some(n) => {
                    verify_kept(&n)?;
                    Some(Box::new(outcome(n.bytes, Some(n.verdict), ModeUsed::Rd)))
                }
                None => None,
            };
            Err(Error::NotReached {
                best,
                smallest_passing_over_cap,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{PlayedDelay, Repeat};

    #[test]
    fn reduced_first_requires_a_feasible_adjacent_bracket() {
        for (cap, failed_index, failed_len, ready) in [
            (1000, 80, 990, true),
            (999, 80, 990, false),
            (1000, 79, 990, false),
            (1000, 80, 970, false),
            (1000, 80, 1010, false),
        ] {
            let mut ledger = Ledger::new(Some(cap));
            ledger.record(probe_of(failed_index, failed_len, scored(74.0, 70.0)));
            ledger.record(probe_of(81, 1000, scored(77.0, 72.0)));
            assert_eq!(reduced_first_is_ready(&ledger, 75.0), ready);
            ledger.record(probe_of(82, 1010, scored(74.0, 72.0)));
            assert!(!reduced_first_is_ready(&ledger, 75.0));
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn stopping_exact_keeps_a_passing_lossy_file_within_the_cap() {
        use std::sync::{Condvar, Mutex};
        use std::thread::{self, ThreadId};
        use std::time::Duration;

        struct Gate {
            exact_thread: ThreadId,
            judged: Mutex<bool>,
            wake_exact: Condvar,
        }

        impl Judge for Gate {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                *self.judged.lock().unwrap() = true;
                self.wake_exact.notify_all();
                Ok(scored(90.0, 89.0))
            }
        }

        impl Stop for Gate {
            fn should_stop(&self) -> bool {
                let judged = self.judged.lock().unwrap();
                if thread::current().id() == self.exact_thread {
                    // Hold Exact until the first lossy file has been judged.
                    let (judged, _) = self
                        .wake_exact
                        .wait_timeout_while(judged, Duration::from_secs(10), |judged| !*judged)
                        .unwrap();
                    assert!(*judged, "lossy search did not reach its judge");
                    true
                } else {
                    *judged
                }
            }
        }

        let input = include_bytes!("../tests/fixtures/scene-block.gif");
        let source = Animation::decode(input, crate::DecodeLimits::default()).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for cap in [None, Some(1)] {
            let result = pool.install(|| {
                let gate = Gate {
                    exact_thread: thread::current().id(),
                    judged: Mutex::new(false),
                    wake_exact: Condvar::new(),
                };
                let mut options = Options::new(crate::Fidelity::Judged(&gate)).stop(&gate);
                if let Some(cap) = cap {
                    options = options.max_bytes(cap);
                }
                run_inner::<false>(&source, &options, &gate, None)
            });
            if cap.is_some() {
                assert!(matches!(result, Err(Error::Stopped)), "{result:?}");
            } else {
                let outcome = result.unwrap();
                assert_eq!(outcome.mode, ModeUsed::Rd);
                assert!(outcome.stopped_early);
                assert!(outcome.verdict.is_some_and(|verdict| verdict.passes()));
            }
        }
    }

    #[test]
    fn only_retained_passing_feasible_files_publish_an_exact_ceiling() {
        let bound = Arc::new(AtomicUsize::new(usize::MAX));
        let mut parent = Ledger {
            ceiling: Some(bound.clone()),
            ..Ledger::new(Some(100))
        };
        parent.keep(vec![0; 20], scored(60.0, 59.0), true);
        parent.keep(vec![0; 101], scored(90.0, 89.0), true);
        assert_eq!(bound.load(Ordering::Relaxed), usize::MAX);
        parent.keep(vec![0; 80], scored(90.0, 89.0), true);
        assert_eq!(bound.load(Ordering::Relaxed), 81);
        let mut alternate = Ledger::new(Some(79));
        alternate.keep(vec![0; 90], scored(90.0, 89.0), true);
        assert_eq!(bound.load(Ordering::Relaxed), 81);
        alternate.keep(vec![0; 70], scored(90.0, 89.0), true);
        assert_eq!(bound.load(Ordering::Relaxed), 81);
        let kept = alternate.winner.take().unwrap();
        parent.keep(kept.bytes, kept.verdict, false);
        assert_eq!(bound.load(Ordering::Relaxed), 71);
        assert_eq!(parent.winner.as_ref().unwrap().bytes.len(), 70);
        assert!(parent.points.is_empty() && alternate.points.is_empty());
    }

    #[test]
    fn exact_one_colour_reuses_encoding_and_preserves_capped_and_failing_rounds() {
        struct Fixed(Verdict);
        impl Judge for Fixed {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Ok(self.0)
            }
        }
        let check = || {
            let mut builder = Animation::builder(17, 13);
            for frame in 0..4 {
                builder
                    .push_pixels(
                        (0..17 * 13)
                            .map(|p| {
                                if frame == 0 || (p + frame * 13) % 7 < 4 {
                                    Px::opaque(25, 70, 110)
                                } else {
                                    Px::TRANSPARENT
                                }
                            })
                            .collect(),
                        PlayedDelay::from_centiseconds(10),
                    )
                    .unwrap();
            }
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
            let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat: crate::Compat::Default,
                effort: crate::Effort::Normal,
                stop: None,
            };
            assert!(plan::lambda_independent(&job));
            for cap in [None, Some(1), Some(4096)] {
                for verdict in [scored(90.0, 89.0), scored(70.0, 69.0)] {
                    let empty = || State {
                        ledger: Ledger::new(cap),
                        tried: Vec::new(),
                        known: Vec::new(),
                        frame_probes: Some(Vec::new()),
                        encodes: 0,
                        stopped: false,
                    };
                    let mut reference = empty();
                    reference
                        .round_inner::<false>(&job, &Fixed(verdict), vec![64, 84, 104], 160)
                        .unwrap();
                    let mut actual = empty();
                    actual
                        .round(&job, &Fixed(verdict), vec![64, 84, 104], 160)
                        .unwrap();
                    assert_eq!(reference.encodes, 3);
                    assert_eq!(actual.encodes, 1);
                    assert_eq!(actual.tried, reference.tried);
                    assert_eq!(actual.known, reference.known);
                    assert_eq!(actual.frame_probes, reference.frame_probes);
                    assert_eq!(actual.ledger.judged, reference.ledger.judged);
                    let points = |state: &State| {
                        state
                            .ledger
                            .points
                            .iter()
                            .map(|p| (p.k, p.len, p.scores, p.passed))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(points(&actual), points(&reference));
                    assert_eq!(
                        actual.ledger.winner.as_ref().map(|p| &p.bytes),
                        reference.ledger.winner.as_ref().map(|p| &p.bytes)
                    );
                    assert_eq!(
                        actual.ledger.near.as_ref().map(|p| &p.bytes),
                        reference.ledger.near.as_ref().map(|p| &p.bytes)
                    );
                    assert_eq!(actual.ledger.over_cap, reference.ledger.over_cap);
                }
            }
        };
        #[cfg(feature = "parallel")]
        for threads in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(check);
        }
        #[cfg(not(feature = "parallel"))]
        check();
    }

    #[test]
    fn identical_round_outputs_share_one_assessment_and_keep_every_point() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Counting(AtomicUsize);
        impl Judge for Counting {
            fn assess(&self, bytes: &[u8]) -> Result<Verdict, crate::JudgeError> {
                assert!(bytes.starts_with(b"GIF89a"));
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Verdict::Scored {
                    mean: 100.0,
                    worst: 100.0,
                    target: 75.0,
                    worst_allowance: 10.0,
                })
            }
        }
        struct Stopped;
        impl Stop for Stopped {
            fn should_stop(&self) -> bool {
                true
            }
        }
        let check = || {
            let mut builder = Animation::builder(16, 16);
            builder
                .push_pixels(
                    (0..256)
                        .map(|p| {
                            if p % 2 == 0 {
                                Px::opaque(255, 0, 0)
                            } else {
                                Px::opaque(0, 0, 255)
                            }
                        })
                        .collect(),
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
            let source = builder.finish().unwrap();
            let analysis = Analysis::new(&source);
            let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
            let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &[],
                compat: crate::Compat::Default,
                effort: crate::Effort::Normal,
                stop: None,
            };
            assert!(!plan::lambda_independent(&job));
            let empty = || State {
                ledger: Ledger::new(None),
                tried: Vec::new(),
                known: Vec::new(),
                frame_probes: None,
                encodes: 0,
                stopped: false,
            };
            let judge = Counting(AtomicUsize::new(0));
            let mut state = empty();
            state.round(&job, &judge, vec![64, 84, 104], 160).unwrap();
            assert_eq!(judge.0.load(Ordering::Relaxed), 1);
            assert_eq!(state.ledger.judged, 1);
            assert_eq!(state.encodes, 3);
            assert_eq!(state.tried, [64, 84, 104]);
            assert_eq!(
                state
                    .ledger
                    .points
                    .iter()
                    .map(|point| point.k)
                    .collect::<Vec<_>>(),
                [64, 84, 104]
            );
            let winner = state.ledger.winner.as_ref().unwrap().bytes.clone();
            state.round(&job, &judge, vec![68, 88, 108], 160).unwrap();
            assert_eq!(judge.0.load(Ordering::Relaxed), 1);
            assert_eq!(state.encodes, 6);
            assert_eq!(state.ledger.points.len(), 6);
            assert_eq!(state.ledger.winner.unwrap().bytes, winner);
            let stopped = Job {
                selected_error: false,
                stop: Some(&Stopped),
                ..job
            };
            let mut cancelled = empty();
            cancelled
                .round(&stopped, &judge, vec![64, 84, 104], 160)
                .unwrap();
            assert!(cancelled.stopped);
            assert_eq!(cancelled.encodes, 0);
            assert_eq!(judge.0.load(Ordering::Relaxed), 1);
        };
        #[cfg(feature = "parallel")]
        for threads in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(check);
        }
        #[cfg(not(feature = "parallel"))]
        check();
    }

    #[test]
    fn a_round_claim_compares_bytes_and_can_resolve_an_earlier_duplicate() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Reject(AtomicUsize);
        impl Judge for Reject {
            fn assess(&self, bytes: &[u8]) -> Result<Verdict, crate::JudgeError> {
                assert_eq!(bytes, b"different");
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Verdict::Fail(crate::FloorFailure::Structure))
            }
        }
        for same in [true, false] {
            let owner = probe_of(104, 4, scored(90.0, 89.0));
            let duplicate = EncodedProbe {
                k: 64,
                bytes: if same {
                    owner.bytes.clone()
                } else {
                    b"different".to_vec()
                },
                print: fingerprint(&owner.bytes),
                started: crate::clock::Instant::now(),
                moments: None,
            };
            let judge = Reject(AtomicUsize::new(0));
            let results = resolve_round(
                vec![
                    Ok(RoundProbe::Duplicate {
                        encoded: duplicate,
                        owner: 104,
                    }),
                    Ok(RoundProbe::Judged(owner)),
                ],
                &judge,
            );
            let probes = results.into_iter().collect::<Result<Vec<_>, _>>().unwrap();
            assert_eq!(probes.iter().map(|p| p.k).collect::<Vec<_>>(), [64, 104]);
            assert_eq!(probes[0].verdict.passes(), same);
            assert_eq!(probes[0].judged, !same);
            assert!(probes[1].verdict.passes());
            assert_eq!(judge.0.load(Ordering::Relaxed), usize::from(!same));
        }
    }

    #[test]
    fn an_owner_judge_error_is_never_used_as_a_duplicate_verdict() {
        struct Fails;
        impl Judge for Fails {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Err(crate::JudgeError("unavailable".to_string()))
            }
        }
        let results = resolve_round(
            vec![
                Ok(RoundProbe::Duplicate {
                    encoded: EncodedProbe {
                        k: 64,
                        bytes: vec![0; 4],
                        print: 0,
                        started: crate::clock::Instant::now(),
                        moments: None,
                    },
                    owner: 104,
                }),
                Err(Error::Judge(crate::JudgeError("unavailable".to_string()))),
            ],
            &Fails,
        );
        assert_eq!(results.len(), 2);
        for result in results {
            assert!(matches!(result, Err(Error::Judge(error)) if error.0 == "unavailable"));
        }
    }

    #[test]
    fn a_smaller_passing_point_bounds_a_larger_bracket_endpoint() {
        let verdict = |mean| Verdict::Scored {
            mean,
            worst: mean - 3.0,
            target: 75.0,
            worst_allowance: 10.0,
        };
        let curve = |fail_len, cap| {
            let mut ledger = Ledger::new(cap);
            for (k, len, mean) in [
                (64, fail_len, 56.0),
                (84, 60_889, 81.0),
                (104, 56_454, 88.0),
            ] {
                ledger.record(probe_of(k, len, verdict(mean)));
            }
            ledger
        };
        let ledger = curve(56_896, None);
        assert!(matches!(
            next_round(&ledger, &[64, 84, 104], 160, 2),
            Next::Done
        ));
        let smaller_fail = curve(50_000, None);
        assert!(matches!(
            next_round(&smaller_fail, &[64, 84, 104], 160, 2),
            Next::Probe(_)
        ));
        let capped = curve(56_896, Some(56_000));
        assert!(matches!(
            next_round(&capped, &[64, 84, 104], 160, 2),
            Next::Probe(_)
        ));
        let mut reversal = curve(56_896, None);
        reversal.record(probe_of(108, 56_000, verdict(74.0)));
        assert!(matches!(
            next_round(&reversal, &[64, 84, 104, 108], 160, 2),
            Next::Probe(_)
        ));
    }

    #[test]
    fn a_judged_alternate_palette_bounds_the_ordinary_brackets_byte_saving() {
        let scored = |mean| Verdict::Scored {
            mean,
            worst: mean - 1.0,
            target: 88.0,
            worst_allowance: 10.0,
        };
        let ordinary = || {
            let mut ledger = Ledger::new(None);
            for (k, len, mean) in [
                (105, 152_078, 86.63),
                (110, 162_172, 87.89),
                (116, 170_042, 89.62),
            ] {
                ledger.record(probe_of(k, len, scored(mean)));
            }
            ledger
        };
        let mut ledger = ordinary();
        let aimed = ledger.aim();
        assert!(matches!(
            next_round(&ledger, &[105, 110, 116], 160, 3),
            Next::Probe(_)
        ));
        ledger.keep(vec![0; 160_108], scored(88.54), true);
        assert_eq!(ledger.aim(), aimed);
        assert_eq!(ledger.points.len(), 3);
        assert!(matches!(
            next_round(&ledger, &[105, 110, 116], 160, 3),
            Next::Done
        ));

        let mut larger = ordinary();
        larger.keep(vec![0; 169_000], scored(88.54), true);
        assert!(matches!(
            next_round(&larger, &[105, 110, 116], 160, 3),
            Next::Probe(_)
        ));

        let mut failed = ordinary();
        failed.keep(vec![0; 150_000], scored(87.99), true);
        assert!(matches!(
            next_round(&failed, &[105, 110, 116], 160, 3),
            Next::Probe(_)
        ));

        let mut capped = ordinary();
        capped.cap = Some(160_000);
        capped.winner = None;
        capped.keep(vec![0; 160_108], scored(88.54), true);
        assert!(matches!(
            next_round(&capped, &[105, 110, 116], 160, 3),
            Next::Probe(_)
        ));
    }

    #[test]
    fn an_alternate_palette_does_not_suppress_reversal_scouts() {
        let scored = |mean| Verdict::Scored {
            mean,
            worst: mean - 1.0,
            target: 88.0,
            worst_allowance: 10.0,
        };
        let mut ledger = Ledger::new(None);
        for (k, len, mean) in [
            (105, 152_078, 86.63),
            (110, 162_172, 87.89),
            (116, 170_042, 89.62),
            (118, 171_000, 87.9),
        ] {
            ledger.record(probe_of(k, len, scored(mean)));
        }
        ledger.keep(vec![0; 160_108], scored(88.54), true);
        assert!(matches!(
            next_round(&ledger, &[105, 110, 116, 118], 160, 3),
            Next::Probe(_)
        ));

        let mut turn = Ledger::new(None);
        for (k, len, mean) in [
            (109, 162_172, 87.89),
            (111, 190_000, 88.4),
            (116, 170_042, 89.62),
        ] {
            turn.record(probe_of(k, len, scored(mean)));
        }
        turn.keep(vec![0; 160_108], scored(88.54), true);
        assert!(
            matches!(next_round(&turn, &[109, 111, 116], 160, 3), Next::Probe(ks) if ks == [112])
        );
    }

    #[test]
    fn deferred_probes_wait_for_a_request_and_reuse_known_verdicts() {
        struct Counting(std::sync::atomic::AtomicUsize);
        impl Judge for Counting {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(scored(90.0, 89.0))
            }
        }
        let judge = Counting(std::sync::atomic::AtomicUsize::new(0));
        let mut state = State {
            ledger: Ledger::new(None),
            tried: vec![],
            known: vec![],
            frame_probes: None,
            encodes: 1,
            stopped: false,
        };
        let encoded = |k| {
            let bytes = vec![1, 3, 5, 7];
            EncodedProbe {
                k,
                print: fingerprint(&bytes),
                bytes,
                started: crate::clock::Instant::now(),
                moments: None,
            }
        };
        let held = encoded(84);
        assert!(state.tried.is_empty());
        assert!(state.ledger.points.is_empty());
        assert_eq!(judge.0.load(Ordering::Relaxed), 0);
        state.accept_deferred(84, Ok(held), &judge).unwrap();
        assert_eq!(state.tried, [84]);
        assert_eq!(state.encodes, 1); // Already charged before acceptance.
        assert_eq!(state.ledger.judged, 1);
        state.encodes += 1;
        state.accept_deferred(85, Ok(encoded(85)), &judge).unwrap();
        assert_eq!(state.tried, [84, 85]);
        assert_eq!(state.encodes, 2);
        assert_eq!(state.ledger.judged, 1);
        assert_eq!(judge.0.load(Ordering::Relaxed), 1);
        state
            .accept_deferred(86, Err(Error::Stopped), &judge)
            .unwrap();
        assert!(state.stopped);
        assert!(matches!(
            state.accept_deferred(87, Err(Error::Internal("deferred failure")), &judge),
            Err(Error::Internal("deferred failure"))
        ));
        assert_eq!(judge.0.load(Ordering::Relaxed), 1);
    }

    fn quiet_indexed_source() -> Animation {
        let mut builder = Animation::builder(201, 201).repeat(Repeat::Infinite);
        for frame in 0..16usize {
            let pixels = (0..201usize * 201)
                .map(|p| {
                    let v = ((p + if p < 16 { frame } else { 0 }) % 200) as u8;
                    Px::opaque(v, v, v)
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        builder.finish().unwrap()
    }

    #[test]
    fn resumed_palette_keeps_the_curve_and_does_not_recharge_completed_work() {
        struct MustNotJudge;
        impl Judge for MustNotJudge {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                panic!("an adjacent inherited bracket needs no new encode or assessment");
            }
        }
        let source = quiet_indexed_source();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared =
            Prepared::new(&analysis, &tree, plan::search_for(crate::Effort::Normal).k).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: crate::Compat::Default,
            effort: crate::Effort::Normal,
            stop: None,
        };
        let blank = || State {
            ledger: Ledger::new(Some(1000)),
            tried: vec![],
            known: vec![],
            frame_probes: None,
            encodes: 0,
            stopped: false,
        };
        let scored = |mean| Verdict::Scored {
            mean,
            worst: mean,
            target: 68.0,
            worst_allowance: 10.0,
        };
        let mut parent = blank();
        parent.ledger.record(Probe {
            k: 70,
            bytes: vec![1; 500],
            verdict: scored(80.0),
            judged: true,
            moments: None,
        });
        parent.encodes = 3;
        parent.ledger.judged = 3;
        let mut early = blank();
        for (k, len, mean) in [(65, 80, 67.0), (66, 100, 69.0)] {
            let bytes = vec![k as u8; len];
            parent.known.push((fingerprint(&bytes), scored(mean)));
            early.tried.push(k);
            early.ledger.record(Probe {
                k,
                bytes,
                verdict: scored(mean),
                judged: true,
                moments: None,
            });
        }
        assert!(!reduced_first_is_ready(&early.ledger, 68.0));
        early.ledger.judged = 0;
        early.ledger.near = None;
        let mut opening = Some((15, early));
        assert!(parent
            .reduced_palette_candidate(&job, &tree, &MustNotJudge, &mut opening)
            .unwrap());
        assert!(opening.is_none());
        assert_eq!(parent.encodes, 3);
        assert_eq!(parent.ledger.judged, 3);
        assert_eq!(parent.known.len(), 2);
        assert_eq!(parent.ledger.points.len(), 1);
        assert_eq!(parent.ledger.points[0].k, 70);
        assert_eq!(parent.ledger.winner.unwrap().bytes, vec![66; 100]);
    }

    #[test]
    fn alternate_palette_preserves_the_original_lambda_fit_and_byte_cap() {
        struct Passing;
        impl Judge for Passing {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Ok(Verdict::Scored {
                    mean: 90.0,
                    worst: 90.0,
                    target: 68.0,
                    worst_allowance: 10.0,
                })
            }
        }
        let source = quiet_indexed_source();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared =
            Prepared::new(&analysis, &tree, plan::search_for(crate::Effort::Normal).k).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: crate::Compat::Default,
            effort: crate::Effort::Normal,
            stop: None,
        };
        assert!(indexed_palette_rd(&job));
        for cap in [1, 200_000] {
            let mut state = State {
                ledger: Ledger::new(Some(cap)),
                tried: vec![66],
                known: vec![],
                frame_probes: None,
                encodes: 0,
                stopped: false,
            };
            state.ledger.record(Probe {
                k: 66,
                bytes: vec![0; 250_000],
                verdict: Passing.assess(&[]).unwrap(),
                judged: false,
                moments: None,
            });
            let mut stale = Some((
                if cap == 1 { 31 } else { 15 },
                State {
                    ledger: Ledger::new(Some(cap + 1)),
                    tried: vec![],
                    known: vec![],
                    frame_probes: None,
                    encodes: 0,
                    stopped: false,
                },
            ));
            stale.as_mut().unwrap().1.ledger.target = state.ledger.target;
            state
                .reduced_palette_candidate(&job, &tree, &Passing, &mut stale)
                .unwrap();
            assert!(
                stale.is_some(),
                "a different cut or byte cap must stay separate"
            );
            assert!((3..=10).contains(&state.encodes));
            assert_eq!(state.tried, [66]);
            assert_eq!(state.ledger.points.len(), 1);
            let original = state.ledger.points[0];
            assert_eq!(
                (original.k, original.len, original.passed),
                (66, 250_000, true)
            );
            assert_eq!(state.ledger.cap, Some(cap));
            if cap == 1 {
                assert!(state.ledger.winner.is_none());
                assert!(state
                    .ledger
                    .over_cap
                    .is_some_and(|size| size > cap && size < 250_000));
            } else {
                assert!(state
                    .ledger
                    .winner
                    .as_ref()
                    .is_some_and(|w| w.bytes.len() <= cap && w.verdict.passes()));
            }
        }
    }

    #[cfg(feature = "judge")]
    #[test]
    fn compact_repair_retires_a_sampled_winner_before_enforcing_the_size_cap() {
        let source = Animation::decode(
            include_bytes!("../tests/fixtures/scene-timeline.gif"),
            crate::DecodeLimits::default(),
        )
        .unwrap();
        let bytes = include_bytes!("../tests/fixtures/scene-timeline-coalesced-low.gif");
        let judge = crate::Ssimulacra2Judge::new(&source, 72.0).unwrap();
        for cap in [None, Some(bytes.len())] {
            let options = Options::new(crate::Fidelity::Judged(&judge));
            let options = match cap {
                Some(cap) => options.max_bytes(cap),
                None => options,
            };
            let mut lossy = Lossy {
                ledger: Ledger::new(cap),
                encodes: 0,
                stopped: false,
                alternatives: Vec::new(),
            };
            lossy
                .ledger
                .keep(bytes.to_vec(), judge.assess(bytes).unwrap(), true);
            assert!(repair_compact_winner(&source, &options, &judge, &mut lossy).unwrap());
            assert!(lossy.encodes > 0);
            if cap.is_some() {
                assert!(lossy.ledger.winner.is_none());
                assert!(lossy.ledger.over_cap.is_some_and(|len| len > bytes.len()));
            } else {
                let winner = lossy.ledger.winner.unwrap();
                assert!(winner.bytes.len() > bytes.len());
                assert!(winner.verdict.passes());
                assert_eq!(
                    judge.frames_below(&winner.bytes, 62.0, None).unwrap(),
                    Some(vec![])
                );
            }
        }
    }

    #[cfg(feature = "judge")]
    #[test]
    fn compact_repair_reuses_a_sound_file_before_original_pixel_replacement() {
        let source = Animation::decode(
            include_bytes!("../tests/fixtures/scene-timeline.gif"),
            crate::DecodeLimits::default(),
        )
        .unwrap();
        let rejected = include_bytes!("../tests/fixtures/scene-timeline-coalesced-low.gif");
        let higher =
            crate::encode(&source, &Options::new(crate::Fidelity::perceptual(82.0))).unwrap();
        let judge = crate::Ssimulacra2Judge::new(&source, 72.0).unwrap();
        let higher_len = higher.bytes.len();
        let verdict = judge.assess(&higher.bytes).unwrap();
        assert!(verdict.passes());
        let mut lossy = Lossy {
            ledger: Ledger::new(None),
            encodes: 0,
            stopped: false,
            alternatives: vec![Kept {
                bytes: higher.bytes,
                verdict,
                moments: None,
            }],
        };
        lossy
            .ledger
            .keep(rejected.to_vec(), judge.assess(rejected).unwrap(), true);
        assert!(repair_compact_winner(
            &source,
            &Options::new(crate::Fidelity::Judged(&judge)),
            &judge,
            &mut lossy
        )
        .unwrap());
        let winner = lossy.ledger.winner.unwrap();
        assert!(
            winner.bytes.len() <= higher_len,
            "{} vs {higher_len}",
            winner.bytes.len()
        );
        assert!(
            winner.bytes.len() < 7295,
            "reuse must improve the original-pixel repair: {}",
            winner.bytes.len()
        );
        assert_eq!(
            judge.frames_below(&winner.bytes, 62.0, None).unwrap(),
            Some(vec![])
        );
    }

    #[test]
    fn frame_probe_cache_never_exceeds_its_byte_cap() {
        let mut cache = Vec::new();
        remember_frame_probe(&mut cache, 77, &vec![0; FRAME_PROBE_CACHE_BYTES - 5]);
        remember_frame_probe(&mut cache, 78, &[1; 6]);
        remember_frame_probe(&mut cache, 79, &[2; 5]);
        assert_eq!(
            cache.iter().map(|(_, bytes)| bytes.len()).sum::<usize>(),
            FRAME_PROBE_CACHE_BYTES
        );
        assert_eq!(
            cache.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![77, 79]
        );
    }

    #[test]
    fn mixed_frames_keep_unreplaced_pixels_and_reject_timing_changes() {
        let build = |colours: [u8; 3], middle_delay: u16| {
            let mut builder = Animation::builder(8, 8).repeat(Repeat::Infinite);
            for (frame, colour) in colours.into_iter().enumerate() {
                let delay = if frame == 1 { middle_delay } else { 10 };
                builder
                    .push_pixels(
                        vec![Px::opaque(colour, 0, 0); 64],
                        PlayedDelay::from_centiseconds(delay),
                    )
                    .unwrap();
            }
            builder.finish().unwrap()
        };
        let source = build([10, 20, 30], 10);
        let low = build([11, 21, 31], 10);
        let high = build([12, 22, 32], 10);
        let mixed = mix_display_frames(&source, &low, &high, &[1]).unwrap();
        assert_eq!(mixed.repeat(), Repeat::Infinite);
        for (frame, expected) in [11, 22, 31].into_iter().enumerate() {
            assert_eq!(mixed.frame(frame).unwrap().0[0], Px::opaque(expected, 0, 0));
            assert_eq!(mixed.frame(frame).unwrap().1.centiseconds(), 10);
        }
        let staged = mix_display_frames(&source, &mixed, &build([13, 23, 33], 10), &[2]).unwrap();
        for (frame, expected) in [11, 22, 33].into_iter().enumerate() {
            assert_eq!(
                staged.frame(frame).unwrap().0[0],
                Px::opaque(expected, 0, 0)
            );
        }
        assert!(mix_display_frames(&source, &low, &build([12, 22, 32], 20), &[1]).is_none());
        let mut merged = Animation::builder(8, 8).repeat(Repeat::Infinite);
        merged
            .push_pixels(
                vec![Px::opaque(11, 0, 0); 64],
                PlayedDelay::from_centiseconds(20),
            )
            .unwrap();
        merged
            .push_pixels(
                vec![Px::opaque(31, 0, 0); 64],
                PlayedDelay::from_centiseconds(10),
            )
            .unwrap();
        let merged = merged.finish().unwrap();
        let repaired = mix_display_frames(&source, &merged, &high, &[1]).unwrap();
        for (frame, expected) in [11, 22, 31].into_iter().enumerate() {
            assert_eq!(
                repaired.frame(frame).unwrap().0[0],
                Px::opaque(expected, 0, 0)
            );
        }
        assert!(mix_display_frames(&source, &merged, &high, &[3]).is_none());
        let mut split = Animation::builder(8, 8).repeat(Repeat::Infinite);
        for (colour, delay) in [(11, 5), (12, 5), (21, 10), (31, 10)] {
            split
                .push_pixels(
                    vec![Px::opaque(colour, 0, 0); 64],
                    PlayedDelay::from_centiseconds(delay),
                )
                .unwrap();
        }
        assert!(aligned_display_frames(&source, &split.finish().unwrap()).is_none());
    }

    #[test]
    fn high_target_prior_only_moves_for_small_busy_unrepresentable_clips() {
        assert_eq!(starting_prior(false, 258, 17_280, None, Some(88.0)), 117);
        assert_eq!(starting_prior(false, 257, 17_280, None, Some(88.0)), 96);
        assert_eq!(starting_prior(true, 258, 17_280, None, Some(88.0)), 96);
        assert_eq!(starting_prior(false, 258, 100_001, None, Some(88.0)), 96);
        assert_eq!(starting_prior(false, 258, 17_280, None, Some(82.0)), 96);
        assert_eq!(starting_prior(false, 258, 17_280, None, None), 96);
    }

    #[test]
    fn low_target_busy_hints_visit_the_same_files_as_direct_targets() {
        struct Recording {
            target: f64,
            hint: Option<f64>,
            files: std::sync::Mutex<Vec<Vec<u8>>>,
        }
        impl Judge for Recording {
            fn target_hint(&self) -> Option<f64> {
                self.hint
            }

            fn assess(&self, bytes: &[u8]) -> Result<Verdict, crate::JudgeError> {
                self.files.lock().unwrap().push(bytes.to_vec());
                Ok(Verdict::Scored {
                    mean: 100.0,
                    worst: 100.0,
                    target: self.target,
                    worst_allowance: 10.0,
                })
            }
        }
        let mut builder = Animation::builder(24, 16);
        for frame in 0..3 {
            builder
                .push_pixels(
                    (0..384)
                        .map(|p| {
                            Px::opaque(
                                (p * 17 + frame * 31) as u8,
                                (p / 24 * 29) as u8,
                                ((p % 24 + p / 24 + frame) * 11) as u8,
                            )
                        })
                        .collect(),
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let run = |target, direct, hint| {
            let judge = Recording {
                target,
                hint,
                files: std::sync::Mutex::new(Vec::new()),
            };
            let options = Options::new(crate::Fidelity::Judged(&judge));
            let result = run_inner::<true>(&source, &options, &judge, direct).unwrap();
            let mut files = judge.files.into_inner().unwrap();
            files.sort();
            (result.bytes, result.encodes, result.judged, files)
        };
        for target in [68.0, 72.0] {
            let direct = run(target, Some(target), None);
            assert_eq!(direct, run(target, None, Some(target)));
            assert_eq!(direct, run(target, Some(target), Some(1.0)));
        }
    }

    #[test]
    fn wide_no_pass_scout_is_only_for_expensive_long_high_target_clips() {
        assert!(wide_no_pass_step(30, 3_657_600, Some(88.0)));
        assert!(!wide_no_pass_step(15, 3_657_600, Some(88.0)));
        assert!(!wide_no_pass_step(30, 1_999_999, Some(88.0)));
        assert!(!wide_no_pass_step(30, 3_657_600, Some(82.0)));
        assert!(!wide_no_pass_step(30, 3_657_600, None));

        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(84, 100, scored(40.0, 40.0)));
        ledger.record(probe_of(95, 120, scored(45.0, 45.0)));
        let close = match next_round(&ledger, &[84, 95], 160, 2) {
            Next::Probe(ks) => ks,
            Next::Done => panic!("must scout"),
        };
        let wide = match next_round_with_policy(&ledger, &[84, 95], 160, 2, true) {
            Next::Probe(ks) => ks,
            Next::Done => panic!("must scout"),
        };
        assert_eq!(wide, vec![close[0], close[1] + 2]);
    }

    #[test]
    fn frame_local_polish_requires_a_meaningful_table_share_and_bounded_work() {
        let scored = |mean, target| Verdict::Scored {
            mean,
            worst: mean,
            target,
            worst_allowance: 10.0,
        };
        let mut rich = vec![0; 3_260];
        rich[10] = 0xf7;
        let mut small = rich.clone();
        small[10] = 0xf4;
        let mut local = rich.clone();
        local[10] = 0x70;
        let low = scored(75.1, 75.0);
        let high = scored(82.8, 82.0);
        assert!(frame_local_polishable(4_320, 4, 255, &rich, low));
        assert!(frame_local_polishable(
            4_320,
            4,
            255,
            &local,
            scored(75.8, 72.0)
        ));
        assert!(frame_local_polishable(4_320, 4, 255, &local, high));
        assert!(frame_local_polishable(4_320, 4, 255, &small, high));
        assert!(frame_local_polishable(
            4_320,
            4,
            255,
            &small,
            scored(75.8, 75.0)
        ));
        assert!(!frame_local_polishable(4_320, 4, 255, &small, low));
        assert!(!frame_local_polishable(4_320, 4, 255, &local, low));
        assert!(!frame_local_polishable(
            4_320,
            4,
            255,
            &small,
            scored(88.1, 88.0)
        ));
        assert!(!frame_local_polishable(10_001, 4, 255, &rich, low));
        assert!(!frame_local_polishable(4_320, 9, 255, &rich, low));
        assert!(!frame_local_polishable(4_320, 4, 128, &rich, low));
        assert!(!frame_local_polishable(4_320, 4, 255, &[0; 6_000], low));
    }

    #[test]
    fn curved_opening_closes_the_measured_bracket_without_changing_the_winner() {
        fn record(ledger: &mut Ledger, k: i32) {
            let (len, mean, worst) = match k {
                64 => (552184, 59.997, 56.419),
                80 => (646126, 73.386, 71.587),
                81 => (656568, 74.022, 71.296),
                82 => (661373, 75.088, 71.361),
                83 => (671159, 76.035, 71.705),
                84 => (678270, 75.508, 72.352),
                104 => (830998, 86.017, 83.982),
                _ => panic!("unexpected measured index"),
            };
            ledger.record(Probe {
                k,
                bytes: vec![0; len],
                verdict: Verdict::Scored {
                    mean,
                    worst,
                    target: 75.0,
                    worst_allowance: 10.0,
                },
                judged: true,
                moments: None,
            });
        }
        for refined in [false, true] {
            let mut ledger = Ledger::new(None);
            let mut tried = vec![64, 84, 104];
            for &k in &tried {
                record(&mut ledger, k);
            }
            let next = next_round(&ledger, &tried, 160, 2);
            let next = if refined {
                curved_opening_refinement(&ledger, &tried, next)
            } else {
                next
            };
            let Next::Probe(probes) = next else {
                panic!("the measured bracket needs refinement");
            };
            assert_eq!(
                probes,
                if refined {
                    vec![81, 82, 83]
                } else {
                    vec![82, 83]
                }
            );
            for &k in &probes {
                record(&mut ledger, k);
                tried.push(k);
            }
            match next_round(&ledger, &tried, 160, 3) {
                Next::Done => assert!(refined),
                Next::Probe(probes) => {
                    assert!(!refined);
                    assert_eq!(probes, vec![80, 81]);
                    for k in probes {
                        record(&mut ledger, k);
                    }
                }
            }
            assert_eq!(ledger.winner.unwrap().bytes.len(), 661373);
        }
    }

    #[test]
    fn quiet_first_round_keeps_the_low_target_prior() {
        assert_eq!(first_round_offsets(true, Some(68.0)), FIRST_ROUND);
        assert_eq!(first_round_offsets(true, Some(72.0)), QUIET_FIRST_ROUND);
        assert_eq!(first_round_offsets(false, Some(88.0)), FIRST_ROUND);
        assert_eq!(first_round_offsets(true, None), FIRST_ROUND);
    }

    #[test]
    fn indexed_opening_pair_retains_the_adjacent_score_fit() {
        for (target, scores) in [
            (72.0, [55.43, 64.37, 76.21]),
            (75.0, [55.27, 66.10, 80.16]),
            (82.0, [59.70, 73.19, 83.81]),
            (88.0, [66.73, 79.37, 86.63]),
        ] {
            let prior = prior_index(Some(target));
            let offsets = first_round_probes(true, 200, 36, 6_220_800, Some(target), prior, true);
            assert_eq!(offsets, [-32, -12]);
            let mut full = Ledger::new(None);
            let mut pair = Ledger::new(None);
            let mut full_tried = Vec::new();
            let mut pair_tried = Vec::new();
            for (offset, mean) in QUIET_FIRST_ROUND.into_iter().zip(scores) {
                let k = prior + offset;
                let verdict = Verdict::Scored {
                    mean,
                    worst: mean - 2.0,
                    target,
                    worst_allowance: 10.0,
                };
                full.record(probe_of(k, (k + 100) as usize, verdict));
                full_tried.push(k);
                if offsets.contains(&offset) {
                    pair.record(probe_of(k, (k + 100) as usize, verdict));
                    pair_tried.push(k);
                }
            }
            assert_eq!(pair.aim(), full.aim());
            let requested = |ledger: &Ledger, tried: &[i32]| match next_round(ledger, tried, 160, 2)
            {
                Next::Done => Vec::new(),
                Next::Probe(ks) => ks,
            };
            assert_eq!(requested(&pair, &pair_tried), requested(&full, &full_tried));
        }
        for hint in [None, Some(68.0)] {
            assert_eq!(
                first_round_probes(true, 200, 36, 6_220_800, hint, 85, true),
                FIRST_ROUND
            );
        }
        assert_eq!(
            first_round_probes(true, 200, 36, 6_220_800, Some(75.0), 96, false),
            QUIET_FIRST_ROUND
        );
    }

    #[test]
    fn medium_animation_omits_high_probe_and_long_high_target_scouts_early() {
        assert_eq!(
            first_round_probes(false, 574, 8, 655_360, Some(75.0), 96, false),
            vec![-32, -12]
        );
        assert_eq!(
            first_round_probes(false, 574, 8, 655_360, Some(88.0), 117, false),
            FIRST_ROUND
        );
        assert_eq!(
            first_round_probes(true, 574, 8, 655_360, Some(75.0), 96, false),
            QUIET_FIRST_ROUND
        );
        assert_eq!(
            first_round_probes(false, 256, 8, 655_360, Some(75.0), 96, false),
            FIRST_ROUND
        );
        assert_eq!(
            first_round_probes(false, 574, 8, 2_000_001, Some(75.0), 96, false),
            FIRST_ROUND
        );
        assert_eq!(
            first_round_probes(false, 256, 30, 3_657_600, Some(88.0), 96, false),
            vec![-32, -12, 32]
        );
        assert_eq!(
            first_round_probes(false, 256, 30, 3_657_600, Some(88.0), 117, false),
            vec![-32, -12, 11]
        );
        assert_eq!(
            first_round_probes(true, 256, 30, 3_657_600, Some(88.0), 96, false),
            QUIET_FIRST_ROUND
        );
    }

    #[test]
    fn temporal_near_miss_requires_both_score_lines() {
        let scored = |mean, worst| Verdict::Scored {
            mean,
            worst,
            target: 68.0,
            worst_allowance: 10.0,
        };
        assert!(temporal_near_miss(scored(65.2, 56.7)));
        assert!(!temporal_near_miss(scored(63.9, 57.0)));
        assert!(!temporal_near_miss(scored(67.0, 53.9)));
        assert!(!temporal_near_miss(Verdict::Fail(
            crate::FloorFailure::WorstBlock
        )));
    }

    #[test]
    fn adjacent_reversed_byte_curve_scouts_for_a_lower_passing_island() {
        let mut ledger = Ledger::new(None);
        ledger.points = vec![
            Point {
                k: 0,
                len: 1427,
                scores: Some((50.0, 47.0)),
                passed: false,
            },
            Point {
                k: 10,
                len: 1635,
                scores: Some((69.5, 67.3)),
                passed: false,
            },
            Point {
                k: 11,
                len: 1627,
                scores: Some((74.5, 72.0)),
                passed: true,
            },
            Point {
                k: 12,
                len: 1627,
                scores: Some((74.6, 72.0)),
                passed: true,
            },
        ];
        let tried = [0, 10, 11, 12];
        assert!(matches!(
            next_round(&ledger, &tried, 255, 5),
            Next::Probe(ks) if ks == [8]
        ));
        ledger.points[1].len = 1600;
        assert!(matches!(next_round(&ledger, &tried, 255, 5), Next::Done));
    }

    #[test]
    fn an_unchanged_palette_does_not_encode_exact_twice() {
        use crate::{Compat, Effort, PlayedDelay};
        struct UncalledJudge;
        impl Judge for UncalledJudge {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                panic!("palette coding must not ask the byte judge")
            }
        }
        let mut builder = Animation::builder(16, 8);
        for shift in [0, 3] {
            let pixels = (0..128)
                .map(|at| {
                    if (at + shift) % 4 == 0 {
                        Px::opaque(255, 255, 255)
                    } else {
                        Px::opaque(0, 0, 0)
                    }
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let original = builder.finish().unwrap();
        let encoded =
            exact::encode(&original, &[], &exact::Settings::new(Compat::Default, None)).unwrap();
        let source = Animation::decode(&encoded, crate::DecodeLimits::default()).unwrap();
        assert!(source.structure().is_some());
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 4).unwrap();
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
        let colours = [[0, 0, 0], [255, 255, 255]];
        assert!(
            encode_palette_candidate(&job, &colours, &UncalledJudge, None, true)
                .unwrap()
                .is_none()
        );
        let duplicate = encode_palette_candidate(&job, &colours, &UncalledJudge, None, false)
            .unwrap()
            .unwrap();
        let exact =
            exact::encode(&source, &[], &exact::Settings::new(Compat::Default, None)).unwrap();
        assert_eq!(duplicate, exact);
    }

    #[test]
    fn busy_palette_probes_require_small_work_and_an_overshooting_winner() {
        let mut winner = Kept {
            bytes: vec![],
            verdict: Verdict::Scored {
                mean: 80.0,
                worst: 70.0,
                target: 75.0,
                worst_allowance: 10.0,
            },
            moments: None,
        };
        assert_eq!(
            palette_cuts(false, 2_000_000, Some(&winner), false),
            [15, 31, 63, 127]
        );
        assert!(palette_cuts(false, 2_000_001, Some(&winner), false).is_empty());
        assert!(palette_cuts(false, 1, None, false).is_empty());
        assert_eq!(palette_cuts(false, 1, None, true), [15, 31, 63, 127]);
        assert!(palette_cuts(false, 2_000_001, None, true).is_empty());
        winner.verdict = Verdict::Scored {
            mean: 79.99,
            worst: 70.0,
            target: 75.0,
            worst_allowance: 10.0,
        };
        assert!(palette_cuts(false, 1, Some(&winner), false).is_empty());
        assert!(palette_cuts(false, 1, Some(&winner), true).is_empty());
        assert_eq!(
            palette_cuts(true, u64::MAX, None, false),
            [2, 3, 4, 7, 15, 31, 63, 127]
        );
        assert_eq!(
            palette_cuts(true, 100_000, None, false),
            [2, 3, 4, 7, 15, 19, 23, 27, 31, 63, 127]
        );
    }

    #[test]
    fn palette_pairing_is_bounded_by_canvas_work_and_mapped_memory() {
        assert_eq!(palette_batch_width(480 * 300, 15), 1);
        assert_eq!(palette_batch_width(40_000, 30), 1);
        assert_eq!(
            palette_batch_width(480 * 300, 30),
            if cfg!(feature = "parallel") { 2 } else { 1 }
        );
        assert_eq!(
            palette_batch_width(1000 * 600, 10),
            if cfg!(feature = "parallel") { 2 } else { 1 }
        );
        assert_eq!(palette_batch_width(1000 * 600, 100), 1);
    }

    #[test]
    fn palette_candidates_preserve_the_timeline_and_masks_in_an_independent_decoder() {
        use crate::{Block, BlockKind, Compat, Effort, PlayedDelay, Repeat};
        struct MaskJudge<'a>(&'a Animation);
        impl Judge for MaskJudge<'_> {
            fn assess(&self, bytes: &[u8]) -> Result<Verdict, crate::JudgeError> {
                let (metadata, frames, _) =
                    zengif::decode_gif(bytes, zengif::Limits::default(), &zengif::Unstoppable)
                        .unwrap();
                assert_eq!((metadata.width, metadata.height), self.0.canvas());
                assert_eq!(metadata.repeat, zengif::Repeat::Count(3));
                let actual: Vec<Vec<bool>> = frames
                    .iter()
                    .flat_map(|frame| {
                        let mask: Vec<bool> = frame.pixels.iter().map(|p| p.a == 0).collect();
                        std::iter::repeat_n(mask, usize::from(frame.delay))
                    })
                    .collect();
                let expected: Vec<Vec<bool>> = crate::testutil::timeline(self.0)
                    .iter()
                    .map(|pixels| pixels.iter().map(|p| p.is_transparent()).collect())
                    .collect();
                assert_eq!(actual, expected);
                assert!(bytes.windows(5).any(|w| w == [0x21, 0xfe, 1, b'x', 0]));
                // Reject every size to exercise the entire palette ladder.
                Ok(Verdict::Fail(crate::FloorFailure::WorstBlock))
            }
        }
        let mut builder = Animation::builder(24, 16).repeat(Repeat::Times(3));
        for t in 0..4usize {
            let pixels = (0..384)
                .map(|p| {
                    if p / 24 == 0 || p % 24 == t + 5 {
                        Px::TRANSPARENT
                    } else {
                        Px::opaque((p % 24 * 9) as u8, (p / 24 * 13) as u8, 90)
                    }
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(t as u16 + 3))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 4).unwrap();
        let blocks = [Block {
            kind: BlockKind::Comment,
            bytes: vec![0x21, 0xfe, 1, b'x', 0],
        }];
        let palette_encodes = palette_cuts(true, 0, None, false).len() as u32;
        for compat in [Compat::Default, Compat::Conservative] {
            let job = Job {
                selected_error: false,
                source: &source,
                analysis: &analysis,
                tree: Some(&tree),
                prepared: &prepared,
                blocks: &blocks,
                compat,
                effort: Effort::Fast,
                stop: None,
            };
            let mut state = State {
                ledger: Ledger::new(None),
                tried: vec![],
                known: vec![],
                frame_probes: None,
                encodes: 0,
                stopped: false,
            };
            state
                .palette_candidates(
                    &job,
                    &tree,
                    &MaskJudge(&source),
                    palette_cuts(true, 0, None, false),
                    false,
                )
                .unwrap();
            assert_eq!(state.encodes, palette_encodes);
            assert!(state.ledger.winner.is_none());
            assert!(state.ledger.near.is_some());
            assert!(
                state.ledger.points.is_empty(),
                "palette size is not a lambda sample"
            );
            struct UncalledJudge;
            impl Judge for UncalledJudge {
                fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                    panic!("a larger palette candidate must not reach the judge")
                }
            }
            let mut dominated = State {
                ledger: Ledger::new(None),
                tried: vec![],
                known: vec![],
                frame_probes: None,
                encodes: 0,
                stopped: false,
            };
            dominated.ledger.winner = Some(Kept {
                bytes: vec![0],
                verdict: Verdict::Scored {
                    mean: 100.0,
                    worst: 100.0,
                    target: 75.0,
                    worst_allowance: 10.0,
                },
                moments: None,
            });
            dominated
                .palette_candidates(
                    &job,
                    &tree,
                    &UncalledJudge,
                    palette_cuts(true, 0, None, false),
                    false,
                )
                .unwrap();
            assert_eq!(dominated.encodes, 0);
            assert_eq!(dominated.ledger.judged, 0);
            assert_eq!(dominated.ledger.winner.unwrap().bytes, [0]);
            struct Stopped;
            impl Stop for Stopped {
                fn should_stop(&self) -> bool {
                    true
                }
            }
            let stopped = Job {
                selected_error: false,
                stop: Some(&Stopped),
                ..job
            };
            state
                .palette_candidates(
                    &stopped,
                    &tree,
                    &MaskJudge(&source),
                    palette_cuts(true, 0, None, false),
                    false,
                )
                .unwrap();
            assert!(state.stopped);
            assert_eq!(state.encodes, palette_encodes);
        }
    }

    fn scored(mean: f64, worst: f64) -> Verdict {
        Verdict::Scored {
            mean,
            worst,
            target: 75.0,
            worst_allowance: 10.0,
        }
    }

    fn probe_of(k: i32, len: usize, verdict: Verdict) -> Probe {
        Probe {
            k,
            bytes: vec![0; len],
            verdict,
            judged: true,
            moments: None,
        }
    }

    #[test]
    fn fast_opening_moves_a_wide_feasible_bracket_toward_its_low_side() {
        let mut ledger = Ledger::new(Some(150));
        ledger.record(probe_of(
            64,
            100,
            Verdict::Fail(crate::FloorFailure::WorstBlock),
        ));
        ledger.record(probe_of(84, 140, scored(85.0, 82.0)));
        let earlier = fast_opening_refinement(&ledger, &[64, 84], Next::Probe(vec![70, 77]));
        assert!(matches!(earlier, Next::Probe(probes) if probes == [70, 74]));

        let mut ledger = Ledger::new(Some(150));
        ledger.record(probe_of(64, 100, scored(65.0, 60.0)));
        ledger.record(probe_of(84, 140, scored(85.0, 82.0)));
        let earlier = fast_opening_refinement(&ledger, &[64, 84], Next::Probe(vec![77, 78, 79]));
        assert!(matches!(earlier, Next::Probe(probes) if probes == [75, 77, 78]));
        ledger.cap = Some(130);
        let original = fast_opening_refinement(&ledger, &[64, 84], Next::Probe(vec![77, 78, 79]));
        assert!(matches!(original, Next::Probe(probes) if probes == [77, 78, 79]));
    }

    #[test]
    fn cap_rescue_scout_is_bounded_to_small_busy_over_cap_searches() {
        let mut ledger = Ledger::new(Some(100));
        assert!(!cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Normal
        ));
        ledger.record(probe_of(64, 110, scored(60.0, 59.0)));
        // No quality pass yet; the measured RD output already exceeds the cap.
        assert!(cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Normal
        ));
        assert!(!cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Fast
        ));
        ledger.record(probe_of(60, 90, scored(55.0, 50.0)));
        assert!(cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Normal
        ));
        ledger.record(probe_of(104, 140, scored(80.0, 79.0)));
        assert!(cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Normal
        ));
        assert!(!cap_palette_scout(
            &ledger,
            true,
            200_000,
            crate::Effort::Normal
        ));
        assert!(!cap_palette_scout(
            &ledger,
            false,
            PARALLEL_CAP_RESCUE_PIXELS + 1,
            crate::Effort::Normal
        ));
        assert!(cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Fast
        ));
        ledger.record(probe_of(87, 90, scored(75.5, 70.0)));
        assert!(!cap_palette_scout(
            &ledger,
            false,
            200_000,
            crate::Effort::Normal
        ));
        let mut high_target = Ledger::new(Some(100));
        high_target.record(probe_of(
            128,
            140,
            Verdict::Scored {
                mean: 89.0,
                worst: 88.0,
                target: 88.0,
                worst_allowance: 10.0,
            },
        ));
        assert!(!cap_palette_scout(
            &high_target,
            false,
            200_000,
            crate::Effort::Normal
        ));
    }

    #[test]
    fn palette_bound_requires_an_over_cap_bracket_without_a_quality_reversal() {
        let mut ledger = Ledger::new(Some(100));
        ledger.record(probe_of(64, 110, scored(60.0, 59.0)));
        assert!(!cap_palette_can_bound(&ledger));
        ledger.record(probe_of(104, 140, scored(80.0, 79.0)));
        assert!(cap_palette_can_bound(&ledger));
        ledger.record(probe_of(108, 150, scored(74.0, 70.0)));
        assert!(!cap_palette_can_bound(&ledger));
        ledger.points.pop();
        ledger.record(probe_of(84, 90, scored(74.0, 70.0)));
        assert!(!cap_palette_can_bound(&ledger));
    }

    #[test]
    fn mapped_bound_returns_to_its_scout_without_becoming_a_lambda_point() {
        struct Passing;
        impl Judge for Passing {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Ok(scored(90.0, 89.0))
            }
        }
        let mut builder = Animation::builder(32, 24);
        builder
            .push_pixels(
                (0..32 * 24)
                    .map(|p| {
                        let v = (p % 200) as u8;
                        Px::opaque(v, v.wrapping_mul(3), 255 - v)
                    })
                    .collect(),
                PlayedDelay::from_centiseconds(5),
            )
            .unwrap();
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: crate::Compat::Default,
            effort: crate::Effort::Normal,
            stop: None,
        };
        let mut state = State {
            ledger: Ledger::new(Some(10_000)),
            tried: vec![64, 104],
            known: Vec::new(),
            frame_probes: None,
            encodes: 0,
            stopped: false,
        };
        state
            .ledger
            .record(probe_of(64, 11_000, scored(60.0, 59.0)));
        state
            .ledger
            .record(probe_of(104, 13_000, scored(90.0, 89.0)));
        let (palette, _, mapped) = state
            .cap_refinement(&job, &tree, &Passing, 160, false)
            .unwrap();
        mapped.unwrap();
        let winner = palette.ledger.winner.unwrap();
        assert!(winner.bytes.len() < 10_000);
        assert!(winner.verdict.passes());
        assert_eq!(state.encodes, 0, "the mapped file closes the RD bracket");
        assert_eq!(state.tried, [64, 104]);
        assert_eq!(state.ledger.points.len(), 2);
        assert!(
            state.ledger.winner.is_none(),
            "the ordinary ledger stays separate"
        );
        assert_eq!(palette.ledger.palette_stop_len, Some(winner.bytes.len()));
        let decoded = Animation::decode(&winner.bytes, crate::DecodeLimits::default()).unwrap();
        assert_eq!(decoded.canvas(), source.canvas());
        assert_eq!(decoded.frame_count(), source.frame_count());
    }

    #[test]
    fn palette_speculation_replays_when_later_rd_winner_tightens_the_ceiling() {
        let mut rd = Ledger::new(Some(200));
        let mut mapped = Ledger::new(Some(200));
        mapped.record(probe_of(0, 120, scored(80.0, 79.0)));
        assert!(!needs_palette_replay(&rd, &mapped));
        rd.record(probe_of(80, 120, scored(80.0, 79.0)));
        assert!(needs_palette_replay(&rd, &mapped));
        mapped.record(probe_of(0, 100, scored(80.0, 79.0)));
        assert!(!needs_palette_replay(&rd, &mapped));
    }

    #[test]
    fn indexed_speculation_replays_when_its_projected_cap_was_too_small() {
        let mut rd = Ledger::new(Some(200));
        rd.record(probe_of(60, 100, scored(64.0, 61.0)));
        rd.record(probe_of(80, 150, scored(74.0, 69.0)));
        assert!(rd.indexed_opening_misses().is_some());
        assert_eq!(rd.indexed_tail_limit(), None);
        rd.keep(vec![0; 140], scored(76.0, 70.0), true);
        assert_eq!(rd.indexed_tail_limit(), Some(76.8));
        assert!(needs_palette_replay(&rd, &Ledger::new(Some(138))));
        assert!(!needs_palette_replay(&rd, &Ledger::new(Some(139))));
        rd.points[1].scores = Some((74.0, 60.0));
        assert_eq!(rd.indexed_tail_limit(), None);
        rd.winner = None;
        assert!(needs_palette_replay(&rd, &Ledger::new(Some(199))));
        assert!(!needs_palette_replay(&rd, &Ledger::new(Some(200))));
    }

    #[test]
    fn gray_refinement_does_not_hide_the_ordinary_ladder_stopping_size() {
        let mut rd = Ledger::new(Some(200));
        rd.record(probe_of(80, 120, scored(80.0, 79.0)));
        let mut mapped = Ledger::new(Some(200));
        mapped.keep(vec![0; 140], scored(80.0, 79.0), true);
        mapped.palette_stop_len = Some(140);
        mapped.keep(vec![0; 110], scored(81.0, 80.0), true);
        assert_eq!(mapped.winner.as_ref().unwrap().bytes.len(), 110);
        assert!(needs_palette_replay(&rd, &mapped));
        rd.winner.as_mut().unwrap().bytes.resize(140, 0);
        assert!(needs_palette_replay(&rd, &mapped));
        rd.winner.as_mut().unwrap().bytes.resize(150, 0);
        assert!(!needs_palette_replay(&rd, &mapped));
        rd.winner = None;
        assert!(!needs_palette_replay(&rd, &mapped));
    }

    #[test]
    fn palette_overlap_workspaces_are_bounded_and_match_palette_batch_width() {
        let parallel = u64::from(cfg!(feature = "parallel"));
        assert_eq!(parallel_palette_workspaces(60_000, 15), parallel);
        assert_eq!(parallel_palette_workspaces(60_000, 30), 2 * parallel);
        assert_eq!(parallel_palette_workspaces(172_800, 36), 2 * parallel);
        assert_eq!(parallel_palette_workspaces(60_000, 34), 2 * parallel);
        assert_eq!(parallel_palette_workspaces(200_000, 40), 2 * parallel);
        assert_eq!(parallel_palette_workspaces(200_000, 41), 0);
        assert_eq!(parallel_palette_workspaces(40_000, 30), parallel);
        assert_eq!(parallel_palette_workspaces(10_000, 30), 0);
        assert_eq!(parallel_palette_workspaces(60_000, 134), 0);
        assert_eq!(parallel_palette_workspaces(40_000, 51), 0);
        assert_eq!(parallel_palette_workspaces(200_001, 2), 0);
        assert_eq!(parallel_palette_workspaces(60_000, 1), 0);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn gray_overlap_preserves_the_serial_search_and_is_thread_count_independent() {
        struct Passing;
        impl Judge for Passing {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Ok(scored(90.0, 89.0))
            }
        }
        let mut builder = Animation::builder(201, 201).repeat(Repeat::Infinite);
        for frame in 0..6 {
            builder
                .push_pixels(
                    (0..201 * 201)
                        .map(|p| {
                            let v = ((p * 11 + frame * 23) % 200) as u8;
                            Px::opaque(v, v, v)
                        })
                        .collect(),
                    PlayedDelay::from_centiseconds(5),
                )
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: crate::Compat::Default,
            effort: crate::Effort::Normal,
            stop: None,
        };
        assert!(gray_palette_scout(&job));
        assert!(!gray_palette_scout(&Job {
            selected_error: false,
            effort: crate::Effort::Fast,
            ..job
        }));
        for cap in [None, Some(1)] {
            let mut options = Options::new(crate::Fidelity::Judged(&Passing)).lossy_only(true);
            if let Some(cap) = cap {
                options = options.max_bytes(cap);
            }
            let before = run_inner::<false>(&source, &options, &Passing, None);
            for threads in [1, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let after = pool.install(|| run_inner::<true>(&source, &options, &Passing, None));
                match (&before, after) {
                    (Ok(reference), Ok(actual)) => {
                        assert_eq!(
                            reference.bytes, actual.bytes,
                            "threads={threads}, cap={cap:?}"
                        );
                        assert_eq!(reference.verdict, actual.verdict);
                        assert_eq!(reference.mode, actual.mode);
                    }
                    (Err(Error::NotReached { .. }), Err(Error::NotReached { .. })) => {}
                    (reference, actual) => {
                        panic!("serial/overlap differ: {reference:?} / {actual:?}")
                    }
                }
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn compact_colour_search_preserves_caps_across_worker_counts() {
        struct Fixed(f64);
        impl Judge for Fixed {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Ok(scored(self.0, self.0 - 1.0))
            }
        }
        let mut builder = Animation::builder(64, 32).repeat(Repeat::Infinite);
        for frame in 0..4 {
            let pixels = (0..64 * 32)
                .map(|p| {
                    Px::opaque(
                        (p * 37 + frame * 11) as u8,
                        (p / 64 * 17 + frame * 23) as u8,
                        (p * 13 + frame * 7) as u8,
                    )
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        // Cover both ordinary palette selection and the low-headroom fallback
        // after frame repair, with the same results on serial and parallel workers.
        for mean in [77.0, 90.0] {
            for cap in [None, Some(1)] {
                let judge = Fixed(mean);
                let mut options = Options::new(crate::Fidelity::Judged(&judge)).lossy_only(true);
                if let Some(cap) = cap {
                    options = options.max_bytes(cap);
                }
                let reference = run_inner::<false>(&source, &options, &judge, None);
                for threads in [1, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let actual =
                        pool.install(|| run_inner::<true>(&source, &options, &judge, None));
                    match (&reference, actual) {
                        (Ok(before), Ok(after)) => {
                            assert_eq!(
                                before.bytes, after.bytes,
                                "mean={mean}, threads={threads}, cap={cap:?}"
                            );
                            assert_eq!(before.verdict, after.verdict);
                            assert_eq!(before.mode, after.mode);
                        }
                        (Err(Error::NotReached { .. }), Err(Error::NotReached { .. })) => {}
                        (before, after) => panic!("compact schedules differ: {before:?}/{after:?}"),
                    }
                }
            }
        }
    }
    #[cfg(feature = "parallel")]
    #[test]
    fn indexed_overlap_preserves_serial_results_and_the_byte_cap() {
        struct Passing;
        impl Judge for Passing {
            fn assess(&self, _: &[u8]) -> Result<Verdict, crate::JudgeError> {
                Ok(scored(90.0, 89.0))
            }
        }
        let mut builder = Animation::builder(201, 201).repeat(Repeat::Infinite);
        for frame in 0..18 {
            let pixels = (0..201 * 201)
                .map(|p| {
                    let v = if (frame * 211..frame * 211 + 4).contains(&p) {
                        (frame * 17 % 200) as u8
                    } else {
                        (p % 200) as u8
                    };
                    Px::opaque(v, v.wrapping_mul(3), 255 - v)
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let analysis = Analysis::new(&source);
        let tree = PaletteTree::new(&analysis, crate::palette::MAX_PALETTE);
        let prepared = Prepared::new(&analysis, &tree, 8).unwrap();
        let job = Job {
            selected_error: false,
            source: &source,
            analysis: &analysis,
            tree: Some(&tree),
            prepared: &prepared,
            blocks: &[],
            compat: crate::Compat::Default,
            effort: crate::Effort::Normal,
            stop: None,
        };
        assert!(indexed_palette_rd(&job));
        assert!(!gray_palette_scout(&job));
        for cap in [None, Some(1)] {
            let mut options = Options::new(crate::Fidelity::Judged(&Passing)).lossy_only(true);
            if let Some(cap) = cap {
                options = options.max_bytes(cap);
            }
            let before = run_inner::<false>(&source, &options, &Passing, None);
            for threads in [1, 4, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let after = pool.install(|| run_inner::<true>(&source, &options, &Passing, None));
                match (&before, after) {
                    (Ok(reference), Ok(actual)) => {
                        assert_eq!(
                            reference.bytes, actual.bytes,
                            "threads={threads}, cap={cap:?}"
                        );
                        assert_eq!(reference.verdict, actual.verdict);
                        assert_eq!(reference.mode, actual.mode);
                    }
                    (Err(Error::NotReached { .. }), Err(Error::NotReached { .. })) => {}
                    (reference, actual) => {
                        panic!("serial/overlap differ: {reference:?} / {actual:?}")
                    }
                }
            }
        }
    }

    #[test]
    fn the_fit_interpolates_between_a_pass_and_a_fail_and_extrapolates_from_one_side() {
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(80, 1000, scored(70.0, 69.0)));
        ledger.record(probe_of(100, 1500, scored(80.0, 79.0)));
        // The mean reaches 75.2 a little past the middle; the worst frame (65.2 needed) is
        // already there at the low end: the mean decides.
        let k = ledger.aim().unwrap();
        assert!((90..=91).contains(&k), "{k}");

        // Both below: extrapolated upwards by the slope of the last two.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(60, 1000, scored(50.0, 50.0)));
        ledger.record(probe_of(70, 1200, scored(60.0, 60.0)));
        assert_eq!(ledger.aim(), Some(86));

        // The worst frame binds when it is far under its mean.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(60, 1000, scored(80.0, 50.0)));
        ledger.record(probe_of(70, 1200, scored(85.0, 55.0)));
        // The worst needs 65.2: 60 + (65.2 - 50) / 0.5 = 90.4; the mean is long satisfied.
        assert_eq!(ledger.aim(), Some(91));
    }

    #[test]
    fn a_structural_failure_raises_the_floor_and_is_not_fitted() {
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(
            0,
            900,
            Verdict::Fail(crate::FloorFailure::WorstBlock),
        ));
        ledger.record(probe_of(50, 1000, scored(70.0, 70.0)));
        let k = ledger.aim().unwrap();
        assert!(k > 50);
        // Only a failure: nothing to fit, no aim (the caller steps up instead).
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(0, 900, Verdict::Fail(crate::FloorFailure::Psnr)));
        assert_eq!(ledger.aim(), None);
    }

    /// A judge-free replay of the planner on a curve: bytes and scores by index, a floor under
    /// which everything fails. Returns the lowest passing index found and the rounds it took.
    fn replay(
        curve: impl Fn(i32) -> (usize, Verdict),
        first: &[i32],
    ) -> (Option<i32>, usize, usize) {
        let max = 160;
        let mut ledger = Ledger::new(None);
        let mut tried: Vec<i32> = Vec::new();
        let mut rounds = 0;
        let mut ks: Vec<i32> = first.to_vec();
        let mut number = 1;
        loop {
            rounds += 1;
            for &k in &ks {
                let (len, verdict) = curve(k);
                ledger.record(probe_of(k, len, verdict));
                tried.push(k);
            }
            number += 1;
            match next_round(&ledger, &tried, max, number) {
                Next::Done => break,
                Next::Probe(next) => ks = next,
            }
        }
        (
            ledger.lowest_passing().map(|p| p.k),
            rounds,
            ledger.points.len(),
        )
    }

    /// Bytes grow by 0.5% an index; scores stay well over the target; a floor fails everything
    /// under `floor`.
    fn curve_with_floor(floor: i32) -> impl Fn(i32) -> (usize, Verdict) {
        move |k| {
            let len = (10_000.0 * 1.005f64.powi(k)) as usize;
            let verdict = if k < floor {
                Verdict::Fail(crate::FloorFailure::WorstBlock)
            } else {
                let mean = 96.0 - 0.1 * f64::from(100 - k).max(0.0);
                scored(mean, mean - 2.0)
            };
            (len, verdict)
        }
    }

    #[test]
    fn a_floor_is_found_in_thirds_of_the_bracket() {
        let prior = prior_index(None);
        let first: Vec<i32> = FIRST_ROUND.iter().map(|offset| prior + offset).collect();
        for floor in [30, 52, 69, 90] {
            let (found, rounds, probes) = replay(curve_with_floor(floor), &first);
            let found = found.expect("the floor is under the top of the first round");
            // The answer is the floor, or a few indices over it where the bytes between are
            // under the tolerance (3% from the fourth round: 6 indices of this curve).
            assert!(found >= floor && found - floor <= 6, "{floor}: {found}");
            assert!(
                rounds <= 4 && probes <= 9,
                "{floor}: {rounds} rounds, {probes} probes"
            );
        }
    }

    #[test]
    fn a_target_the_scores_decide_is_found_from_the_line_through_them() {
        // Scores 0.65 an index from 40 at index 64: 75 at about index 118, nothing floored.
        let curve = |k: i32| {
            let len = (10_000.0 * 1.03f64.powi(k)) as usize;
            let mean = 40.0 + 0.65 * f64::from(k - 64);
            (len, scored(mean, mean - 1.0))
        };
        let (found, rounds, probes) = replay(curve, &[68, 96, 107]);
        let found = found.expect("passes");
        assert!((117..=120).contains(&found), "{found}");
        assert!(
            rounds <= 4 && probes <= 9,
            "{rounds} rounds, {probes} probes"
        );
    }

    #[test]
    fn rounds_bracket_stop_and_give_up() {
        let max = 160;
        // A distant target still follows the measured trend instead of probing the ceiling.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(84, 100, scored(40.0, 40.0)));
        ledger.record(probe_of(95, 120, scored(45.0, 45.0)));
        let tried = vec![84, 95];
        match next_round(&ledger, &tried, max, 2) {
            Next::Probe(ks) => assert!(!ks.contains(&max) && ks.iter().all(|&k| k > 95)),
            Next::Done => panic!("must probe"),
        }
        // The top failed too: out of reach.
        ledger.record(probe_of(max, 400, scored(60.0, 60.0)));
        let tried = vec![84, 95, max];
        assert!(matches!(next_round(&ledger, &tried, max, 3), Next::Done));

        // With only floor failures there is no trend to fit, so still probe feasibility.
        let mut floors = Ledger::new(None);
        floors.record(probe_of(
            84,
            100,
            Verdict::Fail(crate::FloorFailure::WorstBlock),
        ));
        floors.record(probe_of(
            95,
            120,
            Verdict::Fail(crate::FloorFailure::WorstBlock),
        ));
        match next_round(&floors, &[84, 95], max, 2) {
            Next::Probe(ks) => assert!(ks.contains(&max)),
            Next::Done => panic!("must probe"),
        }

        // A bracket narrows, and one whose indices are adjacent is done.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(80, 1000, scored(70.0, 70.0)));
        ledger.record(probe_of(95, 1600, scored(76.0, 76.0)));
        match next_round(&ledger, &[80, 95], max, 2) {
            Next::Probe(ks) => assert!(ks.iter().all(|&k| k > 80 && k < 95)),
            Next::Done => panic!("must probe"),
        }
        ledger.record(probe_of(94, 1550, scored(75.4, 75.4)));
        ledger.record(probe_of(93, 1500, scored(74.9, 74.9)));
        assert!(matches!(
            next_round(&ledger, &[80, 95, 94, 93], max, 3),
            Next::Done
        ));

        // A bracket whose bytes differ by under the tolerance is done at any width.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(
            60,
            10_000,
            Verdict::Fail(crate::FloorFailure::WorstBlock),
        ));
        ledger.record(probe_of(80, 10_050, scored(90.0, 90.0)));
        assert!(matches!(next_round(&ledger, &[60, 80], max, 2), Next::Done));

        // A bracket 2% wide is worth the third round, not the fourth.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(60, 9_800, scored(70.0, 70.0)));
        ledger.record(probe_of(70, 10_000, scored(76.0, 76.0)));
        assert!(matches!(
            next_round(&ledger, &[60, 70], max, 3),
            Next::Probe(_)
        ));
        assert!(matches!(next_round(&ledger, &[60, 70], max, 4), Next::Done));

        // Everything passes, and the lowest passing is bigger than the one above it: stop.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(40, 1700, scored(90.0, 90.0)));
        ledger.record(probe_of(60, 1500, scored(91.0, 91.0)));
        assert!(matches!(next_round(&ledger, &[40, 60], max, 2), Next::Done));

        // A quality-passing local-table switch can make a lower index unexpectedly larger.
        // Inspect a higher neighbour, then keep the lower bracket open while its failing
        // endpoint has more than the tolerance to save against the best passing output.
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(64, 11_027, scored(70.0, 68.0)));
        ledger.record(probe_of(69, 12_358, scored(83.02, 81.35)));
        ledger.record(probe_of(75, 11_789, scored(84.59, 83.05)));
        assert!(matches!(
            next_round(&ledger, &[64, 69, 75], max, 3),
            Next::Probe(ks) if ks == [70]
        ));
        ledger.record(probe_of(70, 11_510, scored(82.60, 80.97)));
        assert!(matches!(
            next_round(&ledger, &[64, 69, 70, 75], max, 4),
            Next::Probe(ks) if ks.len() == 1 && (65..69).contains(&ks[0])
        ));
    }

    #[test]
    fn a_nonmonotone_pass_does_not_hide_a_smaller_one_below_it() {
        let scored = |mean, worst| Verdict::Scored {
            mean,
            worst,
            target: 82.0,
            worst_allowance: 10.0,
        };
        let mut ledger = Ledger::new(None);
        ledger.record(probe_of(64, 11_035, scored(80.62, 78.56)));
        ledger.record(probe_of(69, 12_204, scored(83.65, 81.73)));
        ledger.record(probe_of(70, 11_516, scored(83.32, 81.45)));
        ledger.record(probe_of(71, 11_569, scored(83.65, 81.84)));
        ledger.record(probe_of(84, 12_373, scored(86.64, 85.34)));
        assert!(matches!(
            next_round(&ledger, &[64, 69, 70, 71, 84], 160, 4),
            Next::Probe(ks) if ks == [67]
        ));
    }

    #[test]
    fn a_quality_reversal_keeps_the_lower_half_open_after_a_local_size_turn() {
        let scored = |mean, worst| Verdict::Scored {
            mean,
            worst,
            target: 68.0,
            worst_allowance: 10.0,
        };
        let mut ledger = Ledger::new(None);
        for (k, len, mean, worst) in [
            (64, 37_201, 75.28, 72.41),
            (84, 41_349, 81.16, 79.81),
            (104, 47_932, 88.51, 87.29),
            (40, 35_425, 69.39, 66.22),
            (52, 36_251, 73.62, 70.86),
            (37, 35_323, 69.43, 66.31),
            (38, 35_332, 69.13, 65.70),
            (35, 35_224, 68.69, 65.95),
            (34, 35_259, 68.90, 66.39),
        ] {
            ledger.record(probe_of(k, len, scored(mean, worst)));
        }
        ledger.record(probe_of(
            36,
            35_260,
            Verdict::Fail(crate::FloorFailure::WorstBlock),
        ));
        let tried = [64, 84, 104, 40, 52, 37, 38, 36, 35, 34];
        assert!(matches!(
            next_round(&ledger, &tried, 160, 6),
            Next::Probe(ks) if ks == [24]
        ));
        // The measured k=24 file is 34,978 bytes and passes the application ruler;
        // the old local-turn stop missed this smaller passing candidate.
        ledger.record(probe_of(24, 34_978, scored(68.48, 65.40)));
        assert_eq!(ledger.winner.as_ref().unwrap().bytes.len(), 34_978);
    }

    #[test]
    fn the_ledger_keeps_only_the_smallest_of_each_kind() {
        let mut ledger = Ledger::new(Some(1000));
        ledger.record(probe_of(70, 900, scored(80.0, 80.0)));
        ledger.record(probe_of(60, 800, scored(76.0, 76.0)));
        ledger.record(probe_of(90, 1500, scored(90.0, 90.0)));
        ledger.record(probe_of(50, 700, scored(60.0, 60.0)));
        assert_eq!(ledger.winner.as_ref().map(|w| w.bytes.len()), Some(800));
        assert_eq!(ledger.over_cap, Some(1500));
        assert_eq!(ledger.near.as_ref().map(|w| w.bytes.len()), Some(700));
        assert_eq!(ledger.judged, 4);
    }

    #[test]
    fn the_prior_follows_the_target() {
        assert!(prior_index(Some(88.0)) > prior_index(Some(75.0)));
        assert!(prior_index(Some(68.0)) < prior_index(Some(75.0)));
        assert_eq!(prior_index(None), prior_index(Some(75.0)));
    }

    #[test]
    fn a_file_the_judge_has_seen_is_not_judged_again() {
        assert_ne!(fingerprint(b"abcdefghij"), fingerprint(b"abcdefghik"));
        assert_ne!(fingerprint(b"abcdefgh"), fingerprint(b"abcdefghabcdefgh"));
        let mut ledger = Ledger::new(None);
        let mut p = probe_of(40, 100, scored(80.0, 80.0));
        p.judged = false;
        ledger.record(p);
        ledger.record(probe_of(50, 120, scored(81.0, 81.0)));
        assert_eq!(ledger.judged, 1);
    }
}
