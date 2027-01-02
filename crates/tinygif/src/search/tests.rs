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
