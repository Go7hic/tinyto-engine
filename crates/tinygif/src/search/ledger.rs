use super::*;

/// One probe's result.
pub(super) struct Probe {
    pub(super) k: i32,
    pub(super) bytes: Vec<u8>,
    pub(super) verdict: Verdict,
    /// The judge was asked; false when another probe supplied the same file's verdict.
    pub(super) judged: bool,
    /// Unverified planned moments (checked lazily only if this probe wins).
    pub(super) moments: Option<Vec<crate::plan::Moment>>,
}

/// What the search keeps of a probe once the next ones are in.
#[derive(Clone, Copy, Debug)]
pub(super) struct Point {
    pub(super) k: i32,
    pub(super) len: usize,
    /// (mean, worst); None for a structural failure.
    pub(super) scores: Option<(f64, f64)>,
    pub(super) passed: bool,
}

pub(super) struct Kept {
    pub(super) bytes: Vec<u8>,
    pub(super) verdict: Verdict,
    pub(super) moments: Option<Vec<crate::plan::Moment>>,
}

pub(super) struct Ledger {
    pub(super) ceiling: Option<Arc<AtomicUsize>>,
    pub(super) cap: Option<usize>,
    pub(super) points: Vec<Point>,
    /// The smallest output that passed and fits the cap.
    pub(super) winner: Option<Kept>,
    /// The smallest output that passed but is over the cap.
    pub(super) over_cap: Option<usize>,
    /// The smallest output under the cap that did not pass.
    pub(super) near: Option<Kept>,
    pub(super) target: Option<(f64, f64)>,
    pub(super) judged: u32,
    /// Ordinary passing palette that stopped its ladder, before gray refinement.
    pub(super) palette_stop_len: Option<usize>,
}

impl Ledger {
    pub(super) fn new(cap: Option<usize>) -> Ledger {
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

    pub(super) fn fits(&self, len: usize) -> bool {
        self.cap.is_none_or(|cap| len <= cap)
    }

    pub(super) fn record(&mut self, probe: Probe) {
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
    pub(super) fn keep(&mut self, bytes: Vec<u8>, verdict: Verdict, judged: bool) {
        self.keep_with_moments(bytes, verdict, judged, None);
    }

    pub(super) fn keep_kept(&mut self, kept: Kept, judged: bool) {
        self.keep_with_moments(kept.bytes, kept.verdict, judged, kept.moments);
    }

    pub(super) fn keep_with_moments(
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
    pub(super) fn failing_below(&self, below: i32) -> Option<Point> {
        self.points
            .iter()
            .filter(|p| !p.passed && p.k < below)
            .max_by_key(|p| p.k)
            .copied()
    }

    /// The output at the lowest passing index is no smaller than the next passing one above
    /// it. This is only a local turn in the byte curve, not proof about all lower indices.
    pub(super) fn lower_is_not_smaller(&self, lowest: Point) -> bool {
        self.next_passing_above(lowest)
            .is_some_and(|above| lowest.len >= above.len)
    }

    /// A failed higher index after a lower one has passed proves the quality curve is not
    /// monotone either. Such a turn is a reason to scout below a local byte-size turn.
    pub(super) fn has_failing_above(&self, k: i32) -> bool {
        self.points.iter().any(|point| !point.passed && point.k > k)
    }

    pub(super) fn next_passing_above(&self, lowest: Point) -> Option<Point> {
        self.points
            .iter()
            .filter(|p| p.passed && p.k > lowest.k)
            .min_by_key(|p| p.k)
            .copied()
    }

    /// The lowest index that passed.
    pub(super) fn lowest_passing(&self) -> Option<Point> {
        self.points
            .iter()
            .filter(|p| p.passed)
            .min_by_key(|p| p.k)
            .copied()
    }

    /// The highest index probed.
    pub(super) fn highest(&self) -> Option<i32> {
        self.points.iter().map(|p| p.k).max()
    }

    /// The index at which a series (mean, or worst) is fitted to reach `goal`, interpolating
    /// between the two points that bracket it, extrapolating from the two nearest otherwise.
    pub(super) fn fit(&self, goal: f64, series: impl Fn(&Point) -> Option<f64>) -> Option<f64> {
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
    pub(super) fn aim(&self) -> Option<i32> {
        self.estimate_index(AIM_MARGIN).map(|k| k.ceil() as i32)
    }

    pub(super) fn estimate_index(&self, margin: f64) -> Option<f64> {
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
    pub(super) fn indexed_opening_misses(&self) -> Option<(Point, Point)> {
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
    pub(super) fn indexed_tail_limit(&self) -> Option<f64> {
        let (low, high) = self.indexed_opening_misses()?;
        let winner = self.winner.as_ref()?.bytes.len();
        let bytes_per_step = (high.len - low.len) as f64 / f64::from(high.k - low.k);
        // Give an extrapolated file two percent of headroom against measured bytes.
        let ceiling = winner.saturating_add(winner / 50);
        Some(f64::from(high.k) + (ceiling as f64 - high.len as f64) / bytes_per_step)
    }
}

pub(super) fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The verdicts of files an earlier round already had judged, by fingerprint.
pub(super) type Known = Vec<(u64, Verdict)>;

pub(super) struct EncodedProbe {
    pub(super) k: i32,
    pub(super) bytes: Vec<u8>,
    pub(super) print: u64,
    pub(super) started: crate::clock::Instant,
    pub(super) moments: Option<Vec<crate::plan::Moment>>,
}

impl EncodedProbe {
    pub(super) fn assess(self, judge: &dyn Judge, known: &[(u64, Verdict)]) -> Result<Probe, Error> {
        let (verdict, judged) = match known.iter().find(|(seen, _)| *seen == self.print) {
            Some((_, verdict)) => (*verdict, false),
            None => (judge.assess(&self.bytes).map_err(Error::Judge)?, true),
        };
        Ok(self.finish(verdict, judged))
    }

    pub(super) fn finish(self, verdict: Verdict, judged: bool) -> Probe {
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

pub(super) fn encode_probe(job: &Job<'_>, k: i32) -> Result<EncodedProbe, Error> {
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

pub(super) fn probe(job: &Job<'_>, judge: &dyn Judge, k: i32, known: &Known) -> Result<Probe, Error> {
    encode_probe(job, k)?.assess(judge, known)
}

pub(super) enum RoundProbe {
    Judged(Probe),
    Duplicate { encoded: EncodedProbe, owner: i32 },
}

pub(super) fn resolve_round(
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

pub(super) type PaletteSpeculation = (State, usize, Result<(), Error>);

/// What the lossy half of a search found.
pub(super) struct Lossy {
    pub(super) ledger: Ledger,
    pub(super) encodes: u32,
    pub(super) stopped: bool,
    /// Already-judged alternatives moved from the bounded frame-probe cache.
    pub(super) alternatives: Vec<Kept>,
}

pub(super) fn reduced_first(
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

pub(super) fn reduced_first_is_ready(ledger: &Ledger, target: f64) -> bool {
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

