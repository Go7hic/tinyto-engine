use super::*;

pub(super) enum Next {
    Done,
    Probe(Vec<i32>),
}

/// Fill a clipped opening hedge when the measured score curve bends near a marginal pass.
pub(super) fn curved_opening_refinement(ledger: &Ledger, tried: &[i32], next: Next) -> Next {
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
pub(super) fn fast_opening_refinement(ledger: &Ledger, tried: &[i32], next: Next) -> Next {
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
pub(super) fn next_round(ledger: &Ledger, tried: &[i32], max: i32, number: usize) -> Next {
    next_round_with_policy(ledger, tried, max, number, false)
}

pub(super) fn next_round_with_policy(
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

pub(super) fn finish(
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

