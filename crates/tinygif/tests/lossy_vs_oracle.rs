//! The lossy layer checked by a decoder that shares no code with the encoder (the oracle in
//! `support/oracle.rs`), and the search checked end to end.
//!
//! The contract of a lossy output is that colours may differ and nothing else may: the canvas,
//! the loop count, the played timeline (every moment of the source lasts as long in the output)
//! and the transparency mask of every moment equal the source's. The tests drive random sources
//! (written by the support writer: every disposal, local tables, interlacing, repeated frames,
//! short delays) through fixed-λ encodes and through the whole search.

mod support;

use support::oracle::{compose, Playback};
use support::{RawFrame, RawGif, Rgb};
use tinygif::tooling::Session;
use tinygif::{
    Animation, Block, BlockKind, DecodeLimits, Effort, Error, Fidelity, Judge, JudgeError,
    ModeUsed, Options, PlayedDelay, Px, Stop, Verdict,
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn table(rng: &mut Rng, len: usize) -> Vec<Rgb> {
    (0..len)
        .map(|_| {
            [
                rng.below(256) as u8,
                rng.below(256) as u8,
                rng.below(256) as u8,
            ]
        })
        .collect()
}

/// Why `output` is not a legal lossy version of `source`, or None when it is: the canvas, the
/// loop count, and for every centisecond of the timeline the transparency mask, must be the
/// source's. Colours are free.
fn difference(source: &[u8], output: &[u8]) -> Option<String> {
    let (expected, actual) = match (compose(source), compose(output)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) => return Some(format!("oracle cannot read the source: {e}")),
        (_, Err(e)) => return Some(format!("oracle cannot read the output: {e}")),
    };
    if let Some(why) = mask_difference(&expected, &actual) {
        return Some(why);
    }
    if expected.repeat.is_some() {
        let expected = compose(&support::repeated_stream(source, 3)).unwrap();
        let actual = compose(&support::repeated_stream(output, 3)).unwrap();
        mask_difference(&expected, &actual)
    } else {
        None
    }
}

fn mask_difference(expected: &Playback, actual: &Playback) -> Option<String> {
    if (expected.width, expected.height) != (actual.width, actual.height) {
        return Some("canvas differs".into());
    }
    if expected.repeat != actual.repeat {
        return Some(format!(
            "repeat {:?} became {:?}",
            expected.repeat, actual.repeat
        ));
    }
    let total = |p: &Playback| p.frames.iter().map(|f| u64::from(f.played_cs)).sum::<u64>();
    if total(expected) != total(actual) {
        return Some(format!(
            "played time {} cs became {} cs",
            total(expected),
            total(actual)
        ));
    }
    // Walk both timelines together.
    let (mut i, mut j) = (0usize, 0usize);
    let (mut left_i, mut left_j) = (
        expected.frames.first().map_or(0, |f| f.played_cs),
        actual.frames.first().map_or(0, |f| f.played_cs),
    );
    while i < expected.frames.len() && j < actual.frames.len() {
        let (a, b) = (&expected.frames[i], &actual.frames[j]);
        let same_mask = a
            .rgba
            .iter()
            .zip(&b.rgba)
            .all(|(p, q)| (p[3] == 0) == (q[3] == 0));
        if !same_mask {
            return Some(format!(
                "mask differs where source frame {i} meets output {j}"
            ));
        }
        let step = left_i.min(left_j);
        left_i -= step;
        left_j -= step;
        if left_i == 0 {
            i += 1;
            left_i = expected.frames.get(i).map_or(0, |f| f.played_cs);
        }
        if left_j == 0 {
            j += 1;
            left_j = actual.frames.get(j).map_or(0, |f| f.played_cs);
        }
    }
    (i != expected.frames.len() || j != actual.frames.len())
        .then(|| "the timelines have different lengths".into())
}

#[test]
fn an_initial_opaque_white_run_stays_opaque_in_a_lossy_stream() {
    let mut builder = Animation::builder(16, 16);
    for shift in [0, 3] {
        let pixels = (0..256)
            .map(|at| {
                if (at + shift) % 5 == 0 {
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
    let source = builder.finish().unwrap();
    let source_bytes = tinygif::encode(&source, &Options::new(Fidelity::Exact))
        .unwrap()
        .bytes;
    let decoded = Animation::decode(&source_bytes, DecodeLimits::default()).unwrap();
    let session = Session::new(&decoded, &Options::new(Fidelity::Exact)).unwrap();
    let output = session.encode_at(80).unwrap();
    assert_eq!(difference(&source_bytes, &output), None);
    assert_eq!(compose(&output).unwrap().frames[0].rgba[0][3], 255);
}

/// A random source GIF in the style of the Exact tests: screen-like content, transparency,
/// repeated frames, every disposal.
fn random_gif(rng: &mut Rng) -> Vec<u8> {
    let (width, height) = (1 + rng.below(40) as u16, 1 + rng.below(40) as u16);
    let global_len = 2 + rng.below(63) as usize;
    let global = table(rng, global_len);
    let mut gif = RawGif::new(width, height, Some(global));
    gif.loop_count = [None, Some(0), Some(3)][rng.below(3) as usize];
    let mut previous: Option<RawFrame> = None;
    for _ in 0..1 + rng.below(10) {
        if let Some(repeat) = previous.as_ref().filter(|_| rng.below(4) == 0) {
            gif = gif.frame(repeat.clone().delay(rng.below(4) as u16));
            continue;
        }
        let (fw, fh) = (
            1 + rng.below(u64::from(width)) as u16,
            1 + rng.below(u64::from(height)) as u16,
        );
        let (left, top) = (
            rng.below(u64::from(width - fw) + 1) as u16,
            rng.below(u64::from(height - fh) + 1) as u16,
        );
        let local = rng.below(3) == 0;
        let len = if local {
            2 + rng.below(255) as usize
        } else {
            global_len
        };
        let noisy = rng.below(4) == 0;
        let base = rng.below(len as u64) as u8;
        let pixels = (0..usize::from(fw) * usize::from(fh))
            .map(|_| {
                if noisy || rng.below(8) == 0 {
                    rng.below(len as u64) as u8
                } else {
                    base
                }
            })
            .collect();
        let mut frame = RawFrame::new(left, top, fw, fh, pixels)
            .dispose(rng.below(4) as u8)
            .delay(rng.below(6) as u16);
        if local {
            frame = frame.local(table(rng, len));
        }
        if rng.below(2) == 0 {
            frame = frame.transparent(rng.below(len as u64) as u8);
        }
        if rng.below(4) == 0 {
            frame = frame.interlaced();
        }
        previous = Some(frame.clone());
        gif = gif.frame(frame);
    }
    gif.to_bytes()
}

fn animation(bytes: &[u8]) -> Animation {
    Animation::decode(bytes, DecodeLimits::default()).expect("the source decodes")
}

#[test]
fn lossy_outputs_keep_canvas_loop_timeline_and_masks() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut problems = Vec::new();
    let mut lossy_encodes = 0;
    for n in 0..60 {
        let source_bytes = random_gif(&mut rng);
        let source = animation(&source_bytes);
        let exact = tinygif::encode(&source, &Options::new(Fidelity::Exact)).unwrap();
        let cycles = if source.repeat() == tinygif::Repeat::Once {
            1
        } else {
            3
        };
        assert_eq!(
            support::continuous_timeline(&source_bytes, cycles),
            support::continuous_timeline(&exact.bytes, cycles),
            "exact random source #{n}"
        );
        for effort in [Effort::Fast, Effort::Normal, Effort::Max] {
            let options = Options::new(Fidelity::Exact).effort(effort);
            let Some(session) = Session::new(&source, &options) else {
                continue;
            };
            for k in [0u16, 30, 64, 100, 160] {
                let bytes = match session.encode_at(k) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        problems.push(format!("#{n} {effort:?} k={k}: {error}"));
                        continue;
                    }
                };
                lossy_encodes += 1;
                if let Some(why) = difference(&source_bytes, &bytes) {
                    problems.push(format!("#{n} {effort:?} k={k}: {why}"));
                }
            }
        }
    }
    assert!(lossy_encodes > 400, "only {lossy_encodes} encodes ran");
    assert!(
        problems.is_empty(),
        "{} problems: {problems:#?}",
        problems.len()
    );
}

#[test]
fn a_fixed_lambda_gives_the_same_bytes_every_time() {
    let mut rng = Rng(77);
    for _ in 0..20 {
        let source = animation(&random_gif(&mut rng));
        let options = Options::new(Fidelity::Exact);
        let Some(first) = Session::new(&source, &options) else {
            continue;
        };
        let second = Session::new(&source, &options).unwrap();
        for k in [10u16, 70, 130] {
            assert_eq!(first.encode_at(k).unwrap(), second.encode_at(k).unwrap());
            assert_eq!(first.encode_at(k).unwrap(), first.encode_at(k).unwrap());
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn one_thread_and_many_give_the_same_bytes() {
    let mut rng = Rng(5);
    let sources: Vec<Animation> = (0..12).map(|_| animation(&random_gif(&mut rng))).collect();
    let encode_all = |threads: usize| -> Vec<Vec<Vec<u8>>> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            sources
                .iter()
                .map(|source| {
                    let options = Options::new(Fidelity::Exact);
                    match Session::new(source, &options) {
                        Some(session) => [20u16, 64, 120]
                            .iter()
                            .map(|&k| session.encode_at(k).unwrap())
                            .collect(),
                        None => Vec::new(),
                    }
                })
                .collect()
        })
    };
    let one = encode_all(1);
    assert_eq!(one, encode_all(4));
    assert_eq!(one, encode_all(7));
}

#[cfg(feature = "parallel")]
#[test]
fn four_local_table_trials_keep_the_same_bytes_on_one_and_many_threads() {
    // A whole 256x256 frame crosses FULL_AREA. Each frame uses 15 colours from a larger
    // animation-wide book, leaving three local cuts plus the global table to price.
    let mut builder = Animation::builder(256, 256);
    for frame in 0..3usize {
        let pixels = (0..256usize * 256)
            .map(|at| {
                let colour = frame * 15 + (at / 256 + at % 256) % 15;
                Px::opaque(
                    (colour * 37) as u8,
                    (colour * 71) as u8,
                    (colour * 113) as u8,
                )
            })
            .collect();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let encode = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let session = Session::new(&source, &Options::new(Fidelity::Exact)).unwrap();
                session.encode_at(64).unwrap()
            })
    };
    let serial = encode(1);
    assert_eq!(serial, encode(4));
    assert_eq!(serial, encode(8));
}

#[cfg(feature = "parallel")]
#[test]
fn six_table_prices_on_a_medium_canvas_keep_the_same_bytes_on_one_and_many_threads() {
    // The changed 480x300 patch fits TRIAL_AREA inside a larger canvas. Forty-five colours
    // per frame leave five local sizes plus the global table, including a partial last batch.
    let mut builder = Animation::builder(480, 360);
    for frame in 0..3usize {
        let pixels = (0..480usize * 360)
            .map(|at| {
                if at / 480 >= 300 {
                    return Px::opaque(255, 255, 255);
                }
                let colour = frame * 45 + (at / 480 + at % 480) % 45;
                Px::opaque(
                    (colour * 37) as u8,
                    (colour * 71) as u8,
                    (colour * 113) as u8,
                )
            })
            .collect();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let encode = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                Session::new(&source, &Options::new(Fidelity::Exact))
                    .unwrap()
                    .encode_at(64)
                    .unwrap()
            })
    };
    let serial = encode(1);
    assert_eq!(serial, encode(4));
    assert_eq!(serial, encode(8));
    let playback = compose(&serial).unwrap();
    assert_eq!((playback.width, playback.height), (480, 360));
    assert_eq!(
        playback
            .frames
            .iter()
            .map(|f| f.played_cs as u64)
            .sum::<u64>(),
        15
    );
}

/// A judge that needs no decoder: it scores an output by its size against the Exact one, as if
/// quality fell with the bytes. Monotone, so the search has something to find.
struct SizeJudge {
    reference: usize,
    target: f64,
}

impl Judge for SizeJudge {
    fn assess(&self, bytes: &[u8]) -> Result<Verdict, JudgeError> {
        let ratio = bytes.len() as f64 / self.reference as f64;
        let mean = 100.0 * ratio.clamp(0.0, 1.0);
        Ok(Verdict::Scored {
            mean,
            worst: mean - 2.0,
            target: self.target,
            worst_allowance: 10.0,
        })
    }
}

struct Fixed(Verdict);

impl Judge for Fixed {
    fn assess(&self, _: &[u8]) -> Result<Verdict, JudgeError> {
        Ok(self.0)
    }
}

/// A source with enough content that a lossy encode is worth trying: a drifting gradient with a
/// transparent border and a few repeated frames.
fn busy_source() -> Animation {
    let (w, h) = (64u16, 40u16);
    let mut builder = Animation::builder(w, h).repeat(tinygif::Repeat::Infinite);
    for t in 0..6usize {
        let pixels: Vec<Px> = (0..usize::from(w) * usize::from(h))
            .map(|i| {
                let (x, y) = (i % usize::from(w), i / usize::from(w));
                if x < 4 || y >= 36 - t {
                    Px::TRANSPARENT
                } else {
                    Px::opaque(
                        ((x * 2 + t * 9) % 256) as u8,
                        (y * 3 % 256) as u8,
                        (((x ^ y) * 5) % 256) as u8,
                    )
                }
            })
            .collect();
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(4 + (t % 3) as u16))
            .unwrap();
    }
    builder.finish().unwrap()
}

/// A typing animation on a flat page: dark text with three levels of anti-aliasing, a line more
/// in every frame, and (from frame 1) a few pixels of the lines above drifting by a shade.
fn typed_screen() -> Animation {
    let (w, h) = (160usize, 96usize);
    let page = [245u8, 245, 245];
    let ink = [
        [20u8, 20, 60],
        [90, 90, 120],
        [160, 160, 180],
        [210, 210, 220],
    ];
    let mut rng = Rng(9);
    let mut text = vec![[0u8; 3]; w * h];
    for p in text.iter_mut() {
        *p = page;
    }
    // A gradient strip at the bottom, in every frame: it gives the animation many colours the
    // typed lines never use.
    for y in 88..96 {
        for x in 0..w {
            text[y * w + x] = [(x * 2) as u8, 100, 200 - x as u8];
        }
    }
    let mut builder = Animation::builder(w as u16, h as u16);
    for t in 0..6usize {
        let top = 4 + t * 14;
        for y in top..top + 10 {
            for x in 4..150 {
                if (x * 7 + y * 13 + x * y) % 5 < 2 {
                    text[y * w + x] = ink[(x + y) % 4];
                }
            }
        }
        let mut pixels: Vec<Px> = text.iter().map(|&c| Px::rgb(c)).collect();
        if t > 0 {
            for _ in 0..40 {
                let (x, y) = (
                    4 + rng.below(76) as usize,
                    4 + rng.below(top as u64) as usize,
                );
                let c = text[y * w + x];
                pixels[y * w + x] =
                    Px::opaque(c[0].saturating_sub(3), c[1].saturating_sub(2), c[2]);
            }
        }
        builder
            .push_pixels(pixels, PlayedDelay::from_centiseconds(10))
            .unwrap();
    }
    builder.finish().unwrap()
}

/// Frames of a GIF that carry a local colour table.
fn local_tables(gif: &[u8]) -> usize {
    let mut at = 13;
    if gif[10] & 0x80 != 0 {
        at += 3 << ((gif[10] & 7) + 1);
    }
    let mut locals = 0;
    while gif[at] != 0x3b {
        match gif[at] {
            0x21 => {
                at += 2;
                while gif[at] != 0 {
                    at += 1 + usize::from(gif[at]);
                }
                at += 1;
            }
            0x2c => {
                let flags = gif[at + 9];
                at += 10;
                if flags & 0x80 != 0 {
                    locals += 1;
                    at += 3 << ((flags & 7) + 1);
                }
                at += 1;
                while gif[at] != 0 {
                    at += 1 + usize::from(gif[at]);
                }
                at += 1;
            }
            other => panic!("block {other:#x}"),
        }
    }
    locals
}

#[test]
fn few_colour_frames_get_small_local_tables_and_the_masks_stay() {
    let source = typed_screen();
    let exact = tinygif::encode(&source, &Options::new(Fidelity::Exact))
        .unwrap()
        .bytes;
    let session = Session::new(&source, &Options::new(Fidelity::Exact)).unwrap();
    let mut with_local = 0;
    for k in [32u16, 48, 64, 80, 96] {
        let bytes = session.encode_at(k).unwrap();
        assert_eq!(difference(&exact, &bytes), None, "k={k}");
        assert!(
            bytes.len() < exact.len(),
            "k={k}: {} vs {}",
            bytes.len(),
            exact.len()
        );
        if local_tables(&bytes) > 0 {
            with_local += 1;
        }
    }
    assert!(with_local > 0, "no frame took a local table");
}

fn exact_len(source: &Animation) -> usize {
    tinygif::encode(source, &Options::new(Fidelity::Exact))
        .map(|o| o.bytes.len())
        .unwrap_or(usize::MAX / 2)
}

#[test]
fn the_search_returns_the_smallest_output_the_judge_passes() {
    let source = busy_source();
    // The builder source has more than 256 colours per frame: Exact is unrepresentable here,
    // and the lossy layer still answers.
    assert!(matches!(
        tinygif::encode(&source, &Options::new(Fidelity::Exact)),
        Err(Error::Unrepresentable { .. })
    ));
    // Reference: a lossy size the judge treats as perfect.
    let session = Session::new(&source, &Options::new(Fidelity::Exact)).unwrap();
    let reference = session.encode_at(160).unwrap().len();
    let judge = SizeJudge {
        reference,
        target: 60.0,
    };
    let outcome = tinygif::encode(&source, &Options::new(Fidelity::Judged(&judge))).unwrap();
    assert_eq!(outcome.mode, ModeUsed::Rd);
    let verdict = outcome
        .verdict
        .expect("a lossy outcome carries its verdict");
    assert!(verdict.passes(), "{verdict:?}");
    assert!(outcome.judged >= 2 && outcome.encodes >= 2);
    assert!(!outcome.stopped_early);
    // No index the judge would have passed is smaller than what was returned.
    let smaller_passing = (0..=160u16)
        .step_by(16)
        .filter_map(|k| {
            let bytes = session.encode_at(k).ok()?;
            judge.assess(&bytes).ok()?.passes().then_some(bytes.len())
        })
        .filter(|&len| len < outcome.bytes.len() * 97 / 100)
        .count();
    assert_eq!(
        smaller_passing, 0,
        "the search missed a clearly smaller pass"
    );
    // The output plays like the source (checked through the source's Exact form is impossible
    // here, so through the animation itself).
    let decoded = animation(&outcome.bytes);
    assert_eq!(decoded.canvas(), source.canvas());
    assert_eq!(decoded.frame_count(), source.frame_count());
    for index in 0..source.frame_count() {
        let (a, da) = source.frame(index).unwrap();
        let (b, db) = decoded.frame(index).unwrap();
        assert_eq!(da, db);
        assert!(a
            .iter()
            .zip(b)
            .all(|(p, q)| p.is_transparent() == q.is_transparent()));
    }
}

#[test]
fn a_target_nothing_reaches_is_not_reached_and_names_the_best_try() {
    let source = busy_source();
    let judge = Fixed(Verdict::Scored {
        mean: 10.0,
        worst: 10.0,
        target: 75.0,
        worst_allowance: 10.0,
    });
    match tinygif::encode(&source, &Options::new(Fidelity::Judged(&judge))) {
        Err(Error::NotReached {
            best: Some(best),
            smallest_passing_over_cap: None,
        }) => {
            assert!(best.verdict.is_some_and(|v| !v.passes()));
            assert!(!best.bytes.is_empty());
        }
        other => panic!("{other:?}"),
    }
    // A structural failure everywhere is the same.
    let failing = Fixed(Verdict::Fail(tinygif::FloorFailure::WorstBlock));
    assert!(matches!(
        tinygif::encode(&source, &Options::new(Fidelity::Judged(&failing))),
        Err(Error::NotReached { best: Some(_), .. })
    ));
}

#[test]
fn the_byte_cap_decides_what_may_win() {
    let source = busy_source();
    let session = Session::new(&source, &Options::new(Fidelity::Exact)).unwrap();
    let reference = session.encode_at(160).unwrap().len();
    let judge = SizeJudge {
        reference,
        target: 50.0,
    };
    let uncapped = tinygif::encode(&source, &Options::new(Fidelity::Judged(&judge))).unwrap();
    // A cap above the answer changes nothing.
    let roomy = tinygif::encode(
        &source,
        &Options::new(Fidelity::Judged(&judge)).max_bytes(uncapped.bytes.len() + 1000),
    )
    .unwrap();
    assert_eq!(roomy.bytes, uncapped.bytes);
    // A cap under every passing output is NotReached, reporting the smallest passing size.
    match tinygif::encode(
        &source,
        &Options::new(Fidelity::Judged(&judge)).max_bytes(uncapped.bytes.len() / 2),
    ) {
        Err(Error::NotReached {
            smallest_passing_over_cap: Some(size),
            ..
        }) => assert!(size > uncapped.bytes.len() / 2),
        other => panic!("{other:?}"),
    }
}

#[test]
fn exact_wins_when_it_is_smaller_and_a_sourceless_animation_still_encodes() {
    // Two flat colours: Exact is tiny, no lossy output can beat it.
    let mut builder = Animation::builder(32, 32);
    for step in 0..3u8 {
        builder
            .push_pixels(
                vec![Px::opaque(10 * step, 20, 30); 32 * 32],
                PlayedDelay::from_centiseconds(5),
            )
            .unwrap();
    }
    let source = builder.finish().unwrap();
    let judge = Fixed(Verdict::Scored {
        mean: 99.0,
        worst: 99.0,
        target: 70.0,
        worst_allowance: 10.0,
    });
    // When no lossy output passes, the Exact one (which passes by being identical) answers.
    let failing = Fixed(Verdict::Fail(tinygif::FloorFailure::Psnr));
    let outcome = tinygif::encode(&source, &Options::new(Fidelity::Judged(&failing))).unwrap();
    assert_eq!(outcome.mode, ModeUsed::Exact);
    assert!(outcome.verdict.is_none());
    assert_eq!(outcome.bytes.len(), exact_len(&source));
    // When one passes, the answer is the smaller of the two.
    let outcome = tinygif::encode(&source, &Options::new(Fidelity::Judged(&judge))).unwrap();
    assert!(outcome.bytes.len() <= exact_len(&source));
    assert_eq!(outcome.verdict.is_some(), outcome.mode == ModeUsed::Rd);

    // Nothing opaque at all: there is nothing to code lossily, Exact answers.
    let mut builder = Animation::builder(8, 8);
    builder
        .push_pixels(vec![Px::TRANSPARENT; 64], PlayedDelay::from_centiseconds(5))
        .unwrap();
    let empty = builder.finish().unwrap();
    let outcome = tinygif::encode(&empty, &Options::new(Fidelity::Judged(&judge))).unwrap();
    assert_eq!(outcome.mode, ModeUsed::Exact);

    // Lossy only: the caller codes Exact itself, so it is never the answer, even where it is
    // the smaller, and without a lossy pass there is no answer.
    let lossy_only = Options::new(Fidelity::Judged(&judge)).lossy_only(true);
    let outcome = tinygif::encode(&source, &lossy_only).unwrap();
    assert_eq!(outcome.mode, ModeUsed::Rd);
    let lossy_only = Options::new(Fidelity::Judged(&failing)).lossy_only(true);
    assert!(matches!(
        tinygif::encode(&source, &lossy_only),
        Err(tinygif::Error::NotReached { .. })
    ));
}

#[test]
fn blocks_loop_and_conservative_compat_are_kept() {
    let source = busy_source();
    let comment = Block {
        kind: BlockKind::Comment,
        bytes: vec![0x21, 0xfe, 4, b't', b'e', b's', b't', 0],
    };
    let session = Session::new(
        &source,
        &Options::new(Fidelity::Exact).blocks(vec![comment.clone()]),
    )
    .unwrap();
    let bytes = session.encode_at(80).unwrap();
    let decoded = animation(&bytes);
    assert_eq!(decoded.blocks().len(), 1);
    assert_eq!(decoded.blocks()[0].bytes, comment.bytes);
    assert_eq!(decoded.repeat(), tinygif::Repeat::Infinite);

    let judge = SizeJudge {
        reference: session.encode_at(160).unwrap().len(),
        target: 60.0,
    };
    let outcome = tinygif::encode(
        &source,
        &Options::new(Fidelity::Judged(&judge))
            .compat(tinygif::Compat::Conservative)
            .blocks(vec![comment]),
    )
    .unwrap();
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let mut decoder = options.read_info(&outcome.bytes[..]).unwrap();
    while let Some(frame) = decoder.read_next_frame().unwrap() {
        assert_ne!(frame.dispose, gif::DisposalMethod::Previous);
    }
}

struct StopAfter(std::sync::atomic::AtomicU32, u32);

impl Stop for StopAfter {
    fn should_stop(&self) -> bool {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= self.1
    }
}

#[test]
fn stop_ends_the_search() {
    let source = busy_source();
    let judge = Fixed(Verdict::Scored {
        mean: 99.0,
        worst: 99.0,
        target: 70.0,
        worst_allowance: 10.0,
    });
    // Stopped from the first poll: no candidate exists.
    let stop = StopAfter(Default::default(), 0);
    assert!(matches!(
        tinygif::encode(&source, &Options::new(Fidelity::Judged(&judge)).stop(&stop)),
        Err(Error::Stopped)
    ));
    // Stopped part-way: either Stopped, or a candidate flagged as cut short, never a panic.
    for limit in [2u32, 5, 12, 40] {
        let stop = StopAfter(Default::default(), limit);
        match tinygif::encode(&source, &Options::new(Fidelity::Judged(&judge)).stop(&stop)) {
            Ok(outcome) => assert!(outcome.stopped_early || outcome.judged > 0),
            Err(Error::Stopped) | Err(Error::Unrepresentable { .. }) => {}
            Err(Error::NotReached { .. }) => {}
            Err(other) => panic!("{other:?}"),
        }
    }
}

#[cfg(feature = "judge")]
mod perceptual {
    use super::*;

    fn animated_asset(name: &str) -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        std::fs::read(path).unwrap()
    }

    #[test]
    fn merged_holds_report_every_unsampled_low_source_frame() {
        let source = animation(&animated_asset("scene-timeline.gif"));
        let bytes = animated_asset("scene-timeline-coalesced-low.gif");
        assert_eq!(source.frame_count(), 16);
        assert_eq!(animation(&bytes).frame_count(), 7);
        let judge = tinygif::Ssimulacra2Judge::new(&source, 72.0).unwrap();
        // Preserve the sampled ruler: this file demonstrates why feedback must inspect
        // every source overlap rather than silently refusing a coalesced timeline.
        assert!(judge.assess(&bytes).unwrap().passes());
        assert_eq!(
            judge.frames_below(&bytes, 62.0, None).unwrap(),
            Some(vec![7, 8])
        );
        assert_eq!(
            judge.frames_below(&bytes, 62.0, Some(&[7])).unwrap(),
            Some(vec![7])
        );
        assert_eq!(
            judge.frames_below(&bytes, 62.0, Some(&[0])).unwrap(),
            Some(vec![])
        );
        assert_eq!(judge.frames_below(&bytes, 62.0, Some(&[16])).unwrap(), None);
    }

    #[test]
    fn compact_winners_repair_unsampled_frames_without_changing_playback() {
        let input = animated_asset("scene-timeline.gif");
        let source = animation(&input);
        for target in [68.0, 72.0, 75.0] {
            let result =
                tinygif::encode(&source, &Options::new(Fidelity::perceptual(target))).unwrap();
            let judge = tinygif::Ssimulacra2Judge::new(&source, target).unwrap();
            assert!(judge.assess(&result.bytes).unwrap().passes());
            assert_eq!(
                judge
                    .frames_below(&result.bytes, target - 10.0, None)
                    .unwrap(),
                Some(vec![]),
                "T={target}"
            );
            assert!(difference(&input, &result.bytes).is_none());
            assert!(result.bytes.len() <= exact_len(&source));
            assert!(
                result.bytes.len() <= 4782,
                "T={target}: {} bytes exceeds the frozen legacy-pool result",
                result.bytes.len()
            );
        }
    }

    #[test]
    fn the_built_in_judge_passes_what_it_returns_and_the_output_keeps_its_masks() {
        for name in ["animated-gif-3.gif", "animated-gif-5.gif"] {
            let bytes = animated_asset(name);
            let source = animation(&bytes);
            for target in [60.0, 80.0] {
                let outcome = tinygif::encode(
                    &source,
                    &Options::new(Fidelity::perceptual(target)).effort(Effort::Fast),
                )
                .unwrap();
                if outcome.mode == ModeUsed::Rd {
                    let verdict = outcome.verdict.expect("verdict");
                    assert!(verdict.passes(), "{name} {target}: {verdict:?}");
                }
                assert!(
                    difference(&bytes, &outcome.bytes).is_none(),
                    "{name} {target}: {:?}",
                    difference(&bytes, &outcome.bytes)
                );
                // Never larger than Exact: that is a candidate too.
                assert!(outcome.bytes.len() <= exact_len(&source), "{name} {target}");
            }
        }
    }

    #[test]
    fn tiny_byte_plateaus_are_scouted_with_the_built_in_prior_too() {
        let bytes = animated_asset("animated-gif-4.gif");
        let source = animation(&bytes);
        for target in [68.0, 72.0, 75.0, 82.0] {
            let outcome =
                tinygif::encode(&source, &Options::new(Fidelity::perceptual(target))).unwrap();
            assert!(outcome.bytes.len() <= 727, "T={target}: {outcome:?}");
            assert!(outcome.verdict.is_some_and(|verdict| verdict.passes()));
            assert!(difference(&bytes, &outcome.bytes).is_none());
        }
    }

    #[test]
    fn a_lossy_encode_under_the_built_in_judge_is_repeatable() {
        let bytes = animated_asset("animated-gif-5.gif");
        let source = animation(&bytes);
        let encode = || {
            tinygif::encode(&source, &Options::new(Fidelity::perceptual(70.0)))
                .unwrap()
                .bytes
        };
        assert_eq!(encode(), encode());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn the_whole_search_gives_the_same_bytes_on_one_thread_and_many() {
        let bytes = animated_asset("animated-gif-5.gif");
        let source = animation(&bytes);
        let encode = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let outcome =
                    tinygif::encode(&source, &Options::new(Fidelity::perceptual(72.0))).unwrap();
                (outcome.bytes, outcome.encodes, outcome.judged)
            })
        };
        let one = encode(1);
        assert_eq!(one, encode(4));
        assert_eq!(one, encode(8));
    }

    #[test]
    fn a_gradient_with_many_colours_is_encoded_lossily_and_judged() {
        let source = busy_source();
        let outcome = tinygif::encode(&source, &Options::new(Fidelity::perceptual(40.0)));
        match outcome {
            Ok(out) => {
                assert_eq!(out.mode, ModeUsed::Rd);
                assert!(out.verdict.is_some_and(|v| v.passes()));
            }
            // A floor the 255-colour palette cannot meet is an honest answer too.
            Err(Error::NotReached { .. }) => {}
            Err(other) => panic!("{other:?}"),
        }
    }
}
