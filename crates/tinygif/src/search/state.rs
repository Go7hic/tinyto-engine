use super::*;

pub(super) struct State {
    pub(super) ledger: Ledger,
    pub(super) tried: Vec<i32>,
    pub(super) known: Known,
    /// Completed lambda probes retained only when frame-adaptive repair can use them.
    pub(super) frame_probes: Option<Vec<(i32, Vec<u8>)>>,
    pub(super) encodes: u32,
    pub(super) stopped: bool,
}

pub(super) fn remember_frame_probe(cache: &mut Vec<(i32, Vec<u8>)>, k: i32, bytes: &[u8]) {
    let held: usize = cache.iter().map(|(_, output)| output.len()).sum();
    if bytes.len() <= FRAME_PROBE_CACHE_BYTES.saturating_sub(held) {
        cache.push((k, bytes.to_vec()));
    }
}

/// A busy animation can hit a spatial floor, or pass only with files over the byte cap.
/// A stable palette is another way past either failure, but keep its work on small clips.
pub(super) fn palette_cuts(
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

pub(super) fn cap_palette_scout(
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

pub(super) fn needs_palette_replay(rd: &Ledger, speculative: &Ledger) -> bool {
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

pub(super) fn cap_palette_can_bound(ledger: &Ledger) -> bool {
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
pub(super) fn encode_palette_candidate(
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
pub(super) fn aligned_display_frames(source: &Animation, output: &Animation) -> Option<Vec<usize>> {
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

pub(super) fn mix_display_frames(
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
pub(super) fn repair_compact_winner(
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
pub(super) fn compact_quality_probes(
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
    pub(super) fn reduced_palette_candidate(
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
    pub(super) fn accept_deferred(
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
    pub(super) fn frame_local_candidate(&mut self, job: &Job<'_>, judge: &dyn Judge) -> Result<(), Error> {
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
    pub(super) fn indexed_refinement(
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

    pub(super) fn indexed_tail(&mut self, job: &Job<'_>, judge: &dyn Judge, max: i32) -> Result<(), Error> {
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
    pub(super) fn cap_refinement(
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

    pub(super) fn more_rounds(&mut self, job: &Job<'_>, judge: &dyn Judge, max: i32) -> Result<(), Error> {
        self.more_rounds_from(job, judge, max, 2)
    }

    pub(super) fn more_rounds_from(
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
    pub(super) fn tiny_plateau_candidate(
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
    pub(super) fn fast_plateau_probe(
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
    pub(super) fn frame_adaptive_candidate(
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
    pub(super) fn deeper_frame_adaptive_candidate(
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

    pub(super) fn temporal_candidate(&mut self, job: &Job<'_>, judge: &dyn Judge) -> Result<(), Error> {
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
    pub(super) fn palette_candidates(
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

    pub(super) fn gray_palette_candidate(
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
    pub(super) fn round(
        &mut self,
        job: &Job<'_>,
        judge: &dyn Judge,
        ks: Vec<i32>,
        max: i32,
    ) -> Result<(), Error> {
        self.round_inner::<true>(job, judge, ks, max)
    }

    pub(super) fn round_inner<const REUSE: bool>(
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

