//! Checks the independent oracle (`support::oracle::compose`) against zengif's decoder, and
//! checks both against hand-computed expectations on GIFs written byte by byte.
//!
//! Three conventions differ between the two decoders by design and are compared through the
//! documented mapping rather than failed on:
//!
//! * delay: zengif reports the stored value; the oracle reports what a browser plays
//!   (stored 0 or 1 cs becomes 10 cs).
//! * loop count: zengif's `Once` is "no NETSCAPE block", `Infinite` is a stored 0,
//!   `Count(n)` a stored n; the oracle keeps the stored form.
//! * transparent output pixels: both are reduced to `[0, 0, 0, 0]` before comparing.
//!
//! The remaining differences are real behaviour differences and are pinned per case in
//! `hand_built_gifs` (see the `Zen` expectations) so a change in either side shows up.

mod support;

use std::io::Cursor;
use std::path::{Path, PathBuf};
use support::oracle::{compose, played_delay, Playback, TRANSPARENT};
use support::{RawFrame, RawGif, Rgb};

const R: Rgb = [255, 0, 0];
const G: Rgb = [0, 255, 0];
const B: Rgb = [0, 0, 255];
const Y: Rgb = [255, 255, 0];
const K: Rgb = [0, 0, 0];
const W: Rgb = [255, 255, 255];
const C: Rgb = [0, 255, 255];
const M: Rgb = [255, 0, 255];

fn p4() -> Vec<Rgb> {
    vec![R, G, B, Y]
}
fn p8() -> Vec<Rgb> {
    vec![R, G, B, Y, K, W, C, M]
}

// ---------------------------------------------------------------- zengif side

struct Zen {
    width: u16,
    height: u16,
    /// `None` = no loop block, `Some(0)` = forever, `Some(n)` = n, mapped from zengif's `Repeat`.
    repeat: Option<u16>,
    /// Canonicalised canvas per frame and the stored delay.
    frames: Vec<(Vec<[u8; 4]>, u16)>,
}

fn zengif_compose(bytes: &[u8]) -> Result<Zen, String> {
    let mut dec = zengif::Decoder::new(
        Cursor::new(bytes),
        zengif::Limits::none(),
        &zengif::Unstoppable,
    )
    .map_err(|e| format!("{e:?}"))?;
    let frames = dec.decode_all().map_err(|e| format!("{e:?}"))?;
    let repeat = match dec.repeat() {
        zengif::Repeat::Once => None,
        zengif::Repeat::Infinite => Some(0),
        zengif::Repeat::Count(n) => Some(n),
        other => return Err(format!("unknown repeat {other:?}")),
    };
    Ok(Zen {
        width: dec.width(),
        height: dec.height(),
        repeat,
        frames: frames
            .into_iter()
            .map(|f| {
                let px = f
                    .pixels
                    .iter()
                    .map(|p| {
                        if p.a == 0 {
                            TRANSPARENT
                        } else {
                            [p.r, p.g, p.b, p.a]
                        }
                    })
                    .collect();
                (px, f.delay)
            })
            .collect(),
    })
}

// ------------------------------------------------------------------- comparing

/// Every difference between the oracle and zengif for one file (empty = they agree).
fn diff(oracle: &Playback, zen: &Zen) -> Vec<String> {
    let mut out = Vec::new();
    if (oracle.width, oracle.height) != (zen.width, zen.height) {
        out.push(format!(
            "size {}x{} vs {}x{}",
            oracle.width, oracle.height, zen.width, zen.height
        ));
    }
    if oracle.repeat != zen.repeat {
        out.push(format!("repeat {:?} vs {:?}", oracle.repeat, zen.repeat));
    }
    if oracle.frames.len() != zen.frames.len() {
        out.push(format!(
            "frame count {} vs {}",
            oracle.frames.len(),
            zen.frames.len()
        ));
    }
    let w = usize::from(oracle.width).max(1);
    for (i, (o, (z, zdelay))) in oracle.frames.iter().zip(&zen.frames).enumerate() {
        let bad: Vec<usize> = (0..o.rgba.len().min(z.len()))
            .filter(|&p| o.rgba[p] != z[p])
            .collect();
        if !bad.is_empty() {
            let p = bad[0];
            out.push(format!(
                "frame {i}: {} pixels differ, first at ({}, {}): oracle {:?} zengif {:?}",
                bad.len(),
                p % w,
                p / w,
                o.rgba[p],
                z[p]
            ));
        }
        // Delay convention: zengif stores, the oracle plays.
        if o.played_cs != played_delay(*zdelay) {
            out.push(format!(
                "frame {i}: played delay {} vs stored {} -> {}",
                o.played_cs,
                zdelay,
                played_delay(*zdelay)
            ));
        }
    }
    out
}

// ------------------------------------------------------------------ real files

fn gif_files() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dirs = [root.join("tests/fixtures")];
    let mut files = Vec::new();
    for (index, dir) in dirs.into_iter().enumerate() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if index > 0 && error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => panic!("{}: {error}", dir.display()),
        };
        let mut found: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                p.extension().is_some_and(|e| e == "gif")
                    && (dir.ends_with("media")
                        || dir.ends_with("fixtures")
                        || name.starts_with("animated-gif-"))
            })
            .collect();
        found.sort();
        files.extend(found);
    }
    files
}

#[test]
fn repository_gifs_compose_identically() {
    let files = gif_files();
    assert!(
        files.len() >= 9,
        "expected at least nine bundled synthetic GIFs, found {}",
        files.len()
    );
    let mut problems = Vec::new();
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(path).unwrap();
        let oracle = match compose(&bytes) {
            Ok(o) => o,
            Err(e) => {
                problems.push(format!("{name}: oracle failed: {e}"));
                continue;
            }
        };
        let zen = match zengif_compose(&bytes) {
            Ok(z) => z,
            Err(e) => {
                problems.push(format!("{name}: zengif failed: {e}"));
                continue;
            }
        };
        let raw_delay_diffs = oracle
            .frames
            .iter()
            .zip(&zen.frames)
            .filter(|(o, (_, d))| o.played_cs != u32::from(*d))
            .count();
        let transparent = oracle
            .frames
            .iter()
            .map(|f| f.rgba.iter().filter(|p| p[3] == 0).count())
            .sum::<usize>();
        println!(
            "{name}: {}x{} {} frames, repeat {:?}, {} transparent pixels shown, {} delays clamped by the browser rule",
            oracle.width,
            oracle.height,
            oracle.frames.len(),
            oracle.repeat,
            transparent,
            raw_delay_diffs
        );
        println!("    features: {}", features(&bytes));
        problems.extend(
            diff(&oracle, &zen)
                .into_iter()
                .map(|d| format!("{name}: {d}")),
        );
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// A one-line summary of which compositing features a file uses (disposal methods, transparency,
/// sub-rectangles, local tables, interlacing), read with the `gif` crate's frame headers.
fn features(bytes: &[u8]) -> String {
    let mut dec = gif::DecodeOptions::new()
        .read_info(Cursor::new(bytes))
        .unwrap();
    let (w, h) = (dec.width(), dec.height());
    let mut disposal = [0usize; 4];
    let (mut transparent, mut sub, mut local, mut interlaced) = (0, 0, 0, 0);
    while let Some(f) = dec.next_frame_info().unwrap() {
        disposal[f.dispose as usize] += 1;
        transparent += usize::from(f.transparent.is_some());
        sub += usize::from((f.left, f.top, f.width, f.height) != (0, 0, w, h));
        local += usize::from(f.palette.is_some());
        interlaced += usize::from(f.interlaced);
    }
    format!(
        "disposal any/keep/bg/prev {disposal:?}, with transparent index {transparent}, sub-rect {sub}, local table {local}, interlaced {interlaced}"
    )
}

// ------------------------------------------------------------ hand-built GIFs

/// What zengif is expected to do with a case.
enum Zengif {
    /// Same frames as the oracle.
    Agrees,
    /// Refuses the file because a frame leaves the logical screen (it enables the gif crate's
    /// frame consistency check; browsers clip instead).
    Rejects,
    /// Decodes it but shows these frames instead (the oracle's own are in `Case::frames`).
    Shows(&'static [&'static str]),
}

struct Case {
    name: &'static str,
    gif: RawGif,
    /// Expected canvas per frame: rows joined by `/`, `.` transparent, letters as the consts above.
    frames: &'static [&'static str],
    /// Expected played delays, when the case is about delays.
    delays: Option<&'static [u32]>,
    repeat: Option<Option<u16>>,
    zengif: Zengif,
}

fn letter(p: [u8; 4]) -> char {
    match p {
        TRANSPARENT => '.',
        [255, 0, 0, 255] => 'R',
        [0, 255, 0, 255] => 'G',
        [0, 0, 255, 255] => 'B',
        [255, 255, 0, 255] => 'Y',
        [0, 0, 0, 255] => 'K',
        [255, 255, 255, 255] => 'W',
        [0, 255, 255, 255] => 'C',
        [255, 0, 255, 255] => 'M',
        _ => '?',
    }
}

fn art(canvas: &[[u8; 4]], width: usize) -> String {
    canvas
        .chunks(width)
        .map(|row| row.iter().map(|&p| letter(p)).collect::<String>())
        .collect::<Vec<_>>()
        .join("/")
}

fn check(case: &Case) -> Vec<String> {
    let bytes = case.gif.to_bytes();
    let tag = |m: String| format!("{}: {m}", case.name);
    let mut out = Vec::new();
    let oracle = match compose(&bytes) {
        Ok(o) => o,
        Err(e) => return vec![tag(format!("oracle failed: {e}"))],
    };
    let w = usize::from(oracle.width);
    let shown: Vec<String> = oracle.frames.iter().map(|f| art(&f.rgba, w)).collect();
    if shown != case.frames {
        out.push(tag(format!(
            "oracle shows {shown:?}, spec says {:?}",
            case.frames
        )));
    }
    if let Some(d) = case.delays {
        let got: Vec<u32> = oracle.frames.iter().map(|f| f.played_cs).collect();
        if got != d {
            out.push(tag(format!("oracle plays delays {got:?}, expected {d:?}")));
        }
    }
    if let Some(r) = case.repeat {
        if oracle.repeat != r {
            out.push(tag(format!(
                "oracle repeat {:?}, expected {r:?}",
                oracle.repeat
            )));
        }
    }
    match (&case.zengif, zengif_compose(&bytes)) {
        (Zengif::Agrees, Ok(z)) => out.extend(diff(&oracle, &z).into_iter().map(tag)),
        (Zengif::Agrees, Err(e)) => out.push(tag(format!("zengif failed: {e}"))),
        (Zengif::Rejects, Ok(_)) => out.push(tag(
            "zengif was expected to reject this file but decoded it".into(),
        )),
        (Zengif::Rejects, Err(e)) if e.contains("out-of-bounds") => {}
        (Zengif::Rejects, Err(e)) => {
            out.push(tag(format!("zengif rejected it for another reason: {e}")))
        }
        (Zengif::Shows(expected), Ok(z)) => {
            let got: Vec<String> = z.frames.iter().map(|(px, _)| art(px, w)).collect();
            if got != *expected {
                out.push(tag(format!("zengif shows {got:?}, pinned as {expected:?}")));
            }
        }
        (Zengif::Shows(_), Err(e)) => out.push(tag(format!("zengif failed: {e}"))),
    }
    out
}

fn cases() -> Vec<Case> {
    let g = |w, h| RawGif::new(w, h, Some(p4()));
    vec![
        Case {
            name: "background disposal then a smaller frame",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 4, 4, 0).dispose(2))
                .frame(RawFrame::solid(1, 1, 2, 2, 1)),
            frames: &["RRRR/RRRR/RRRR/RRRR", "..../.GG./.GG./...."],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "background disposal clears only the frame's rectangle",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 4, 4, 0))
                .frame(RawFrame::solid(0, 0, 2, 2, 1).dispose(2))
                .frame(RawFrame::solid(3, 3, 1, 1, 2)),
            frames: &[
                "RRRR/RRRR/RRRR/RRRR",
                "GGRR/GGRR/RRRR/RRRR",
                "..RR/..RR/RRRR/RRRB",
            ],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "previous disposal twice in a row",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 4, 4, 2))
                .frame(RawFrame::solid(0, 0, 2, 2, 0).dispose(3))
                .frame(RawFrame::solid(2, 2, 2, 2, 3).dispose(3))
                .frame(RawFrame::solid(0, 3, 1, 1, 1)),
            frames: &[
                "BBBB/BBBB/BBBB/BBBB",
                "RRBB/RRBB/BBBB/BBBB",
                "BBBB/BBBB/BBYY/BBYY",
                "BBBB/BBBB/BBBB/GBBB",
            ],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "previous overlapping the previous frame's area",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 4, 4, 2))
                .frame(RawFrame::solid(0, 0, 3, 3, 0).dispose(3))
                .frame(RawFrame::solid(1, 1, 3, 3, 3).dispose(3))
                .frame(RawFrame::solid(0, 0, 1, 1, 1).dispose(3)),
            frames: &[
                "BBBB/BBBB/BBBB/BBBB",
                "RRRB/RRRB/RRRB/BBBB",
                "BBBB/BYYY/BYYY/BYYY",
                "GBBB/BBBB/BBBB/BBBB",
            ],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "previous on the very first frame restores a blank canvas",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 2, 2, 0).dispose(3))
                .frame(RawFrame::solid(3, 3, 1, 1, 1)),
            frames: &["RR../RR../..../....", "..../..../..../...G"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "previous, background and keep mixed",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 4, 4, 2))
                .frame(RawFrame::solid(0, 0, 2, 2, 0).dispose(3))
                .frame(RawFrame::solid(2, 0, 2, 2, 1).dispose(2))
                .frame(RawFrame::solid(0, 3, 1, 1, 3)),
            frames: &[
                "BBBB/BBBB/BBBB/BBBB",
                "RRBB/RRBB/BBBB/BBBB",
                "BBGG/BBGG/BBBB/BBBB",
                "BB../BB../BBBB/YBBB",
            ],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "transparent index over earlier content",
            gif: g(4, 2)
                .frame(RawFrame::solid(0, 0, 4, 2, 0))
                .frame(RawFrame::new(0, 0, 4, 2, vec![3, 2, 3, 2, 2, 3, 2, 3]).transparent(3)),
            frames: &["RRRR/RRRR", "RBRB/BRBR"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "transparent index on the first frame shows nothing, not the background colour",
            gif: g(2, 2).frame(RawFrame::new(0, 0, 2, 2, vec![1, 3, 3, 0]).transparent(3)),
            // background_index is 1 (green); it must not show.
            frames: &["G./.R"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "transparent over a previous-disposed frame",
            gif: g(4, 2)
                .frame(RawFrame::solid(0, 0, 4, 2, 0))
                .frame(
                    RawFrame::new(0, 0, 4, 2, vec![3, 2, 3, 2, 3, 3, 2, 2])
                        .transparent(3)
                        .dispose(3),
                )
                .frame(RawFrame::solid(0, 0, 1, 1, 1)),
            frames: &["RRRR/RRRR", "RBRB/RRBB", "GRRR/RRRR"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "local palette replaces the global one for its frame only",
            gif: g(4, 2)
                .frame(RawFrame::new(0, 0, 4, 2, vec![0, 1, 2, 3, 0, 1, 2, 3]))
                .frame(
                    RawFrame::new(0, 0, 4, 2, vec![0, 1, 2, 3, 0, 1, 2, 3]).local(vec![W, C, M, K]),
                )
                .frame(RawFrame::new(0, 0, 4, 2, vec![0, 1, 0, 1, 1, 0, 1, 0]).local(vec![K, W]))
                .frame(RawFrame::new(0, 0, 4, 2, vec![3, 2, 1, 0, 3, 2, 1, 0])),
            frames: &["RGBY/RGBY", "WCMK/WCMK", "KWKW/WKWK", "YBGR/YBGR"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "local palettes only, no global table",
            gif: RawGif::new(2, 1, None)
                .frame(RawFrame::new(0, 0, 2, 1, vec![0, 1]).local(vec![C, M]))
                .frame(RawFrame::new(0, 0, 2, 1, vec![1, 0]).local(vec![Y, B])),
            frames: &["CM", "BY"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "frame partly outside the canvas is clipped, including its disposal",
            gif: g(4, 4)
                .frame(RawFrame::new(2, 2, 3, 3, vec![0, 1, 2, 1, 2, 3, 2, 3, 0]).dispose(2))
                .frame(RawFrame::solid(0, 0, 1, 1, 3)),
            frames: &["..../..../..RG/..GB", "Y.../..../..../...."],
            delays: None,
            repeat: None,
            zengif: Zengif::Rejects,
        },
        Case {
            name: "frame entirely outside the canvas changes nothing",
            gif: g(2, 2)
                .frame(RawFrame::solid(0, 0, 2, 2, 0))
                .frame(RawFrame::solid(5, 5, 2, 2, 1))
                .frame(RawFrame::solid(1, 0, 3, 1, 2)),
            frames: &["RR/RR", "RR/RR", "RB/RR"],
            delays: None,
            repeat: None,
            zengif: Zengif::Rejects,
        },
        Case {
            name: "interlaced frame is shown top to bottom",
            gif: RawGif::new(2, 8, Some(p8())).frame(
                RawFrame::new(0, 0, 2, 8, (0..8u8).flat_map(|y| [y, y]).collect()).interlaced(),
            ),
            frames: &["RR/GG/BB/YY/KK/WW/CC/MM"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "interlaced frame with an offset and a height that is not a multiple of 8",
            gif: RawGif::new(3, 7, Some(p8())).frame(
                RawFrame::new(0, 1, 3, 5, (0..5u8).flat_map(|y| [y, y, y]).collect()).interlaced(),
            ),
            frames: &[".../RRR/GGG/BBB/YYY/KKK/..."],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "interlaced frame followed by a non-interlaced one",
            gif: RawGif::new(2, 4, Some(p4()))
                .frame(RawFrame::new(0, 0, 2, 4, vec![0, 0, 1, 1, 2, 2, 3, 3]).interlaced())
                .frame(RawFrame::new(0, 1, 2, 2, vec![3, 3, 0, 0])),
            frames: &["RR/GG/BB/YY", "RR/YY/RR/YY"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "delays 0, 1, 2, 3, 10, none",
            gif: g(1, 1)
                .frame(RawFrame::solid(0, 0, 1, 1, 0).delay(0))
                .frame(RawFrame::solid(0, 0, 1, 1, 1).delay(1))
                .frame(RawFrame::solid(0, 0, 1, 1, 2).delay(2))
                .frame(RawFrame::solid(0, 0, 1, 1, 3).delay(3))
                .frame(RawFrame::solid(0, 0, 1, 1, 0).delay(10))
                .frame(RawFrame::solid(0, 0, 1, 1, 1).no_gce()),
            frames: &["R", "G", "B", "Y", "R", "G"],
            delays: Some(&[10, 10, 2, 3, 10, 10]),
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "large delay is kept",
            gif: g(1, 1).frame(RawFrame::solid(0, 0, 1, 1, 0).delay(65535)),
            frames: &["R"],
            delays: Some(&[65535]),
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "first frame smaller than the canvas",
            gif: g(4, 4)
                .frame(RawFrame::solid(1, 1, 2, 2, 0))
                .frame(RawFrame::solid(0, 0, 4, 1, 1)),
            frames: &["..../.RR./.RR./....", "GGGG/.RR./.RR./...."],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "reserved disposal values 4 to 7 behave like keep",
            gif: g(4, 4)
                .frame(RawFrame::solid(0, 0, 2, 2, 0).dispose(5))
                .frame(RawFrame::solid(3, 3, 1, 1, 1).dispose(7))
                .frame(RawFrame::solid(2, 0, 1, 1, 2)),
            frames: &[
                "RR../RR../..../....",
                "RR../RR../..../...G",
                "RRB./RR../..../...G",
            ],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "frames without a graphic control extension keep and do not dispose",
            gif: g(2, 2)
                .frame(RawFrame::solid(0, 0, 2, 2, 0).no_gce())
                .frame(RawFrame::solid(1, 1, 1, 1, 1).no_gce()),
            frames: &["RR/RR", "RR/RG"],
            delays: None,
            repeat: None,
            zengif: Zengif::Agrees,
        },
        Case {
            name: "index past the colour table: oracle keeps the canvas, zengif erases it",
            gif: RawGif::new(2, 2, Some(vec![R, G]))
                .frame(RawFrame::new(0, 0, 2, 2, vec![0, 1, 1, 0]))
                .frame(RawFrame::new(0, 0, 2, 2, vec![2, 0, 1, 3])),
            frames: &["RG/GR", "RR/GR"],
            delays: None,
            repeat: None,
            zengif: Zengif::Shows(&["RG/GR", ".R/G."]),
        },
        Case {
            name: "loop count: none",
            gif: {
                let mut x = g(1, 1).frame(RawFrame::solid(0, 0, 1, 1, 0));
                x.loop_count = None;
                x
            },
            frames: &["R"],
            delays: None,
            repeat: Some(None),
            zengif: Zengif::Agrees,
        },
        Case {
            name: "loop count: forever",
            gif: g(1, 1).frame(RawFrame::solid(0, 0, 1, 1, 0)),
            frames: &["R"],
            delays: None,
            repeat: Some(Some(0)),
            zengif: Zengif::Agrees,
        },
        Case {
            name: "loop count: 3",
            gif: {
                let mut x = g(1, 1).frame(RawFrame::solid(0, 0, 1, 1, 0));
                x.loop_count = Some(3);
                x
            },
            frames: &["R"],
            delays: None,
            repeat: Some(Some(3)),
            zengif: Zengif::Agrees,
        },
    ]
}

#[test]
fn hand_built_gifs() {
    let mut problems = Vec::new();
    let cases = cases();
    for case in &cases {
        problems.extend(check(case));
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}

/// The writer's uncompressed LZW must survive a larger palette and bigger images too, so the
/// cases above are not passing through a lucky corner of the writer.
#[test]
fn raw_writer_round_trips_through_both_decoders() {
    let table: Vec<Rgb> = (0..=255u8).map(|i| [i, 255 - i, i / 2]).collect();
    let (w, h) = (37u16, 29u16);
    let px: Vec<u8> = (0..usize::from(w) * usize::from(h))
        .map(|i| (i * 7 % 256) as u8)
        .collect();
    let bytes = RawGif::new(w, h, Some(table.clone()))
        .frame(RawFrame::new(0, 0, w, h, px.clone()))
        .to_bytes();
    let oracle = compose(&bytes).unwrap();
    let expect: Vec<[u8; 4]> = px
        .iter()
        .map(|&i| {
            [
                table[usize::from(i)][0],
                table[usize::from(i)][1],
                table[usize::from(i)][2],
                255,
            ]
        })
        .collect();
    assert_eq!(oracle.frames[0].rgba, expect);
    assert!(diff(&oracle, &zengif_compose(&bytes).unwrap()).is_empty());
}

// ------------------------------------------------------------ random GIFs

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Random animations that stay inside the canvas and inside the colour table, using every
/// disposal method, transparency, local tables and interlacing in random combinations.
/// Both decoders must agree pixel for pixel; this is what shakes out ordering mistakes
/// (disposal vs. draw, restore-previous chains) that hand-picked cases can miss.
#[test]
fn random_animations_agree() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut problems = Vec::new();
    for n in 0..400 {
        let (cw, ch) = (1 + rng.below(12) as u16, 1 + rng.below(12) as u16);
        let gsize = 2 + rng.below(7) as usize; // 2..=8 colours
        let table = |rng: &mut Rng, len: usize| -> Vec<Rgb> {
            (0..len)
                .map(|_| {
                    [
                        rng.below(256) as u8,
                        rng.below(256) as u8,
                        rng.below(256) as u8,
                    ]
                })
                .collect()
        };
        let global = table(&mut rng, gsize);
        let mut gif = RawGif::new(cw, ch, Some(global));
        gif.loop_count = [None, Some(0), Some(2)][rng.below(3) as usize];
        for _ in 0..1 + rng.below(8) {
            let (fw, fh) = (
                1 + rng.below(u64::from(cw)) as u16,
                1 + rng.below(u64::from(ch)) as u16,
            );
            let (left, top) = (
                rng.below(u64::from(cw - fw) + 1) as u16,
                rng.below(u64::from(ch - fh) + 1) as u16,
            );
            let local = rng.below(3) == 0;
            let len = if local {
                2 + rng.below(7) as usize
            } else {
                gsize
            };
            let pixels = (0..usize::from(fw) * usize::from(fh))
                .map(|_| rng.below(len as u64) as u8)
                .collect();
            let mut f = RawFrame::new(left, top, fw, fh, pixels)
                .dispose(rng.below(4) as u8)
                .delay(rng.below(5) as u16);
            if local {
                f = f.local(table(&mut rng, len));
            }
            if rng.below(2) == 0 {
                f = f.transparent(rng.below(len as u64) as u8);
            }
            if rng.below(3) == 0 {
                f = f.interlaced();
            }
            if rng.below(8) == 0 {
                f = f.no_gce();
            }
            gif = gif.frame(f);
        }
        let bytes = gif.to_bytes();
        let oracle = match compose(&bytes) {
            Ok(o) => o,
            Err(e) => {
                problems.push(format!("random #{n}: oracle failed: {e}"));
                continue;
            }
        };
        match zengif_compose(&bytes) {
            Ok(z) => problems.extend(
                diff(&oracle, &z)
                    .into_iter()
                    .map(|d| format!("random #{n}: {d}")),
            ),
            Err(e) => problems.push(format!("random #{n}: zengif failed: {e}")),
        }
    }
    assert!(problems.is_empty(), "\n{}", problems.join("\n"));
}
