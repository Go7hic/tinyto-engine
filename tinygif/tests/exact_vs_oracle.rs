//! Exact mode checked by a decoder that shares no code with the encoder: the oracle in
//! `support/oracle.rs` was written from the GIF89a specification without reading `src/`, so a
//! disposal or transparency mistake common to the encoder and its own `Screen` shows up here.
//!
//! Two animations play the same when, after merging neighbouring moments that show the same
//! picture (their played times added), the moments, the canvas and the loop count are equal.

mod support;

use support::oracle::{compose, Playback};
use support::{RawFrame, RawGif, Rgb};
use tinygif::{Animation, Compat, DecodeLimits, Fidelity, Options};

#[test]
fn grouped_palette_replays_preserve_controls_and_continuous_cycles() {
    for transparency in [false, true] {
        for disposal in [1, 2, 3] {
            for repeat in [None, Some(0), Some(2)] {
                let mut gif = RawGif::new(20, 5, None);
                gif.loop_count = repeat;
                for i in 0..12u16 {
                    let mut colours: Vec<_> = (0..100u16)
                        .map(|c| {
                            let n = 4 * c + i % 4;
                            [n as u8, (n >> 8) as u8, 80]
                        })
                        .collect();
                    let mut pixels: Vec<_> = (0..100u8).collect();
                    let mut frame = RawFrame::new(0, 0, 20, 5, pixels.clone())
                        .delay(3 + i)
                        .dispose(disposal);
                    if transparency {
                        colours.push([0, 0, 0]);
                        pixels[0] = 100;
                        frame.pixels = pixels;
                        frame.transparent = Some(100);
                    }
                    frame.local = Some(colours);
                    gif.frames.push(frame);
                }
                let input = gif.to_bytes();
                let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
                for compat in [Compat::Default, Compat::Conservative] {
                    let options = Options::new(Fidelity::Exact).compat(compat);
                    let output = tinygif::encode(&source, &options).unwrap();
                    assert_eq!(
                        support::continuous_timeline(&input, 3),
                        support::continuous_timeline(&output.bytes, 3)
                    );
                }
            }
        }
    }
}

#[test]
fn a_better_source_stream_is_kept_without_leaking_unrequested_metadata() {
    let input = include_bytes!("fixtures/scene-timeline-coalesced-low.gif");
    let header = 13
        + if input[10] & 0x80 != 0 {
            3usize << ((input[10] & 7) + 1)
        } else {
            0
        };
    let mut decorated = input[..header].to_vec();
    decorated.extend_from_slice(&[0x21, 0xfe, 3, b'o', b'l', b'd', 0]);
    decorated.extend_from_slice(&input[header..]);
    decorated.extend_from_slice(b"private trailing data");
    let source = Animation::decode(&decorated, DecodeLimits::default()).unwrap();
    let output = tinygif::encode(
        &source,
        &Options::new(Fidelity::Exact).max_bytes(input.len()),
    )
    .unwrap();
    assert!(output.bytes.len() <= input.len());
    assert!(Animation::decode(&output.bytes, DecodeLimits::default())
        .unwrap()
        .blocks()
        .is_empty());
    assert!(!output
        .bytes
        .windows(7)
        .any(|w| w == [0x21, 0xfe, 3, b'o', b'l', b'd', 0]));
    assert_eq!(output.bytes.last(), Some(&0x3b));
    assert_eq!(
        support::continuous_timeline(input, 3),
        support::continuous_timeline(&output.bytes, 3)
    );

    let block = tinygif::Block {
        kind: tinygif::BlockKind::Comment,
        bytes: vec![0x21, 0xfe, 3, b'n', b'e', b'w', 0],
    };
    let carried = tinygif::encode(
        &source,
        &Options::new(Fidelity::Exact).blocks(vec![block.clone()]),
    )
    .unwrap();
    assert_eq!(
        Animation::decode(&carried.bytes, DecodeLimits::default())
            .unwrap()
            .blocks(),
        &[block]
    );
    assert_eq!(
        support::continuous_timeline(input, 3),
        support::continuous_timeline(&carried.bytes, 3)
    );
}

/// The pictures a viewer sees, each with how long it stays, neighbours with the same picture
/// merged.
fn timeline(playback: &Playback) -> Vec<(Vec<[u8; 4]>, u32)> {
    let mut moments: Vec<(Vec<[u8; 4]>, u32)> = Vec::new();
    for shown in &playback.frames {
        match moments.last_mut() {
            Some((rgba, played)) if *rgba == shown.rgba => *played += shown.played_cs,
            _ => moments.push((shown.rgba.clone(), shown.played_cs)),
        }
    }
    moments
}

/// Why `output` does not play like `source`, or None when it does.
fn difference(source: &[u8], output: &[u8]) -> Option<String> {
    let (expected, actual) = match (compose(source), compose(output)) {
        (Ok(expected), Ok(actual)) => (expected, actual),
        (Err(e), _) => return Some(format!("oracle cannot read the source: {e}")),
        (_, Err(e)) => return Some(format!("oracle cannot read the output: {e}")),
    };
    if (expected.width, expected.height) != (actual.width, actual.height) {
        return Some("canvas differs".into());
    }
    if expected.repeat != actual.repeat {
        return Some(format!(
            "repeat {:?} became {:?}",
            expected.repeat, actual.repeat
        ));
    }
    if expected.repeat.is_some()
        && support::continuous_timeline(source, 3) != support::continuous_timeline(output, 3)
    {
        return Some("continuous playback differs across three cycles".into());
    }
    let (expected, actual) = (timeline(&expected), timeline(&actual));
    if expected.len() != actual.len() {
        return Some(format!(
            "{} distinct moments became {}",
            expected.len(),
            actual.len()
        ));
    }
    for (index, ((want, want_cs), (got, got_cs))) in expected.iter().zip(&actual).enumerate() {
        if want_cs != got_cs {
            return Some(format!("moment {index} plays {got_cs} cs, not {want_cs}"));
        }
        if let Some(pixel) = want.iter().zip(got).position(|(a, b)| a != b) {
            return Some(format!(
                "moment {index} pixel {pixel} is {:?}, not {:?}",
                got[pixel], want[pixel]
            ));
        }
    }
    None
}

fn exact(source: &[u8], compat: Compat) -> Result<Vec<u8>, String> {
    let animation =
        Animation::decode(source, DecodeLimits::default()).map_err(|e| format!("{e:?}"))?;
    tinygif::encode(&animation, &Options::new(Fidelity::Exact).compat(compat))
        .map(|outcome| outcome.bytes)
        .map_err(|e| format!("{e:?}"))
}

fn check_file(name: &str, source: &[u8], problems: &mut Vec<String>) {
    for compat in [Compat::Default, Compat::Conservative] {
        match exact(source, compat) {
            Ok(output) => {
                if let Some(why) = difference(source, &output) {
                    problems.push(format!("{name} ({compat:?}): {why}"));
                }
            }
            // A source that needs Previous replayed cannot be kept exact without Previous.
            Err(e) if compat == Compat::Conservative && e.contains("Unrepresentable") => {}
            Err(e) => problems.push(format!("{name} ({compat:?}): {e}")),
        }
    }
}

fn gifs_in(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().is_some_and(|ext| ext == "gif"))
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    paths
}

/// Bundled and optional Tinyto fixtures, plus GIFs in `TINYGIF_EXTRA_GIFS`
/// (using the platform path-list separator), e.g. the w8 corpus.
#[test]
fn exact_output_of_real_gifs_plays_like_the_source() {
    let mut dirs = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    if let Some(extra) = std::env::var_os("TINYGIF_EXTRA_GIFS") {
        dirs.extend(std::env::split_paths(&extra));
    }
    let mut problems = Vec::new();
    let mut checked = 0;
    for path in dirs.iter().flat_map(|dir| gifs_in(dir)) {
        let source = std::fs::read(&path).unwrap();
        check_file(&path.display().to_string(), &source, &mut problems);
        checked += 1;
    }
    assert!(checked >= 9, "only {checked} GIFs found");
    assert!(problems.is_empty(), "{problems:#?}");
}

/// A palette candidate rebuilt from the same displayed pixels must not be a second, smaller
/// Exact plan. This lets the judged search skip identity mappings when its Exact task runs beside
/// it. A frame that needs source-structure replay is excluded because the rebuilt input cannot
/// represent it as an Exact GIF at all. Accumulating loops are checked against
/// their actual repeated stream: first-pass RGBA alone cannot represent that history.
#[test]
fn rebuilding_frames_preserves_the_plan_when_loop_semantics_also_match() {
    let mut dirs = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    if let Some(extra) = std::env::var_os("TINYGIF_EXTRA_GIFS") {
        dirs.extend(std::env::split_paths(&extra));
    }
    let mut checked = 0;
    for path in dirs.iter().flat_map(|dir| gifs_in(dir)) {
        let input = std::fs::read(&path).unwrap();
        let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
        let (width, height) = source.canvas();
        let mut builder = Animation::builder(width, height).repeat(source.repeat());
        for frame in 0..source.frame_count() {
            let (pixels, delay) = source.frame(frame).unwrap();
            builder.push_pixels(pixels.to_vec(), delay).unwrap();
        }
        let rebuilt = builder.finish().unwrap();
        let options = Options::new(Fidelity::Exact);
        let Ok(rebuilt_bytes) = tinygif::encode(&rebuilt, &options) else {
            continue;
        };
        let source_bytes = tinygif::encode(&source, &options).unwrap();
        let cycles = if source.repeat() == tinygif::Repeat::Once {
            1
        } else {
            2
        };
        let original = support::continuous_timeline(&input, cycles);
        assert_eq!(
            original,
            support::continuous_timeline(&source_bytes.bytes, cycles),
            "source cycle: {}",
            path.display()
        );
        if original != support::continuous_timeline(&rebuilt_bytes.bytes, cycles) {
            // Composed first-pass pixels do not retain an accumulating source's
            // packet/disposal effects. Rebuilding declares fixed repeated images.
            let first = compose(&input).unwrap().frames;
            let mut expected: Vec<(Vec<[u8; 4]>, u64)> = Vec::new();
            for _ in 0..cycles {
                for frame in &first {
                    if let Some((_, duration)) =
                        expected.last_mut().filter(|(p, _)| p == &frame.rgba)
                    {
                        *duration += u64::from(frame.played_cs);
                    } else {
                        expected.push((frame.rgba.clone(), u64::from(frame.played_cs)));
                    }
                }
            }
            assert_eq!(
                expected,
                support::continuous_timeline(&rebuilt_bytes.bytes, cycles),
                "builder cycle: {}",
                path.display()
            );
            continue;
        }
        assert!(
            source_bytes.bytes.len() <= rebuilt_bytes.bytes.len(),
            "{}: decoded source {} bytes, rebuilt plan {} bytes",
            path.display(),
            source_bytes.bytes.len(),
            rebuilt_bytes.bytes.len()
        );
        checked += 1;
    }
    assert!(checked >= 3, "only {checked} exact plans checked");
}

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

/// Random animations written by the support writer (not by tinygif or the gif crate): every
/// disposal, transparency, local tables, interlacing, frames without a GCE, repeated frames
/// and short delays, on canvases big enough for real crops.
#[test]
fn exact_output_of_random_gifs_plays_like_the_source() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut problems = Vec::new();
    for n in 0..300 {
        let (width, height) = (1 + rng.below(40) as u16, 1 + rng.below(40) as u16);
        let global_len = 2 + rng.below(63) as usize;
        let global = table(&mut rng, global_len);
        let mut gif = RawGif::new(width, height, Some(global));
        gif.loop_count = [None, Some(0), Some(3)][rng.below(3) as usize];
        let mut previous: Option<RawFrame> = None;
        for _ in 0..1 + rng.below(10) {
            // Now and then the same frame again, so merging and Previous get exercised.
            if let Some(repeat) = previous.as_ref().filter(|_| rng.below(4) == 0) {
                let frame = repeat.clone().delay(rng.below(4) as u16);
                gif = gif.frame(frame);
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
            // Mostly flat areas with a few colours, as screen content is, sometimes noise.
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
                frame = frame.local(table(&mut rng, len));
            }
            if rng.below(2) == 0 {
                frame = frame.transparent(rng.below(len as u64) as u8);
            }
            if rng.below(4) == 0 {
                frame = frame.interlaced();
            }
            if rng.below(8) == 0 {
                frame = frame.no_gce();
            }
            previous = Some(frame.clone());
            gif = gif.frame(frame);
        }
        check_file(&format!("random #{n}"), &gif.to_bytes(), &mut problems);
    }
    assert!(
        problems.is_empty(),
        "{} problems: {problems:#?}",
        problems.len()
    );
}
