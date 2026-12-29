//! Helpers shared by the unit tests: a tiny PRNG, a round trip of an LZW stream through the
//! `gif` decoder, and random animations.

use crate::animation::PlayedDelay;
use crate::lzw::{self, ParseSpec, Trie};
use crate::source::{Disposal, Rect};
use crate::write::{self, Layout, OutFrame};
use crate::{Block, Repeat};

/// xorshift64*: enough randomness for tests, and the same on every platform.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number in `0..n`.
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }

    pub(crate) fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// Writes `codes` as the only frame of a GIF (a local table of `1 << min_code_size` entries,
/// `width` pixels per row) and returns the indices `gif` 0.14 decodes from it.
pub(crate) fn decode_indices(
    codes: &[u16],
    min_code_size: u8,
    width: u16,
    height: u16,
) -> Result<Vec<u8>, String> {
    let frame = OutFrame {
        rect: Rect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        },
        delay: PlayedDelay::from_centiseconds(10),
        disposal: Disposal::Keep,
        transparent: None,
        local: Some(vec![[0, 0, 0]; 1 << min_code_size]),
        min_code_size,
        data: lzw::pack(codes, min_code_size),
    };
    let layout = Layout {
        canvas: (width, height),
        repeat: Repeat::Once,
        blocks: &[] as &[Block],
        global: None,
    };
    let bytes = write::write(&layout, &[frame]);
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    options.check_lzw_end_code(true);
    let mut decoder = options.read_info(&bytes[..]).map_err(|e| e.to_string())?;
    let frame = decoder
        .read_next_frame()
        .map_err(|e| e.to_string())?
        .ok_or("no frame")?;
    Ok(frame.buffer.to_vec())
}

/// Parses `cells` with `spec`, decodes the stream with `gif`, and checks that every decoded
/// symbol is legal for its pixel. Returns the parse for further checks.
pub(crate) fn round_trip(cells: &[u16], spec: &ParseSpec, width: u16) -> lzw::Parsed {
    assert_eq!(cells.len() % usize::from(width), 0);
    let mut trie = Trie::new();
    let parsed = lzw::parse(cells, spec, &mut trie).expect("every pixel has a legal symbol");
    let height = (cells.len() / usize::from(width)) as u16;
    let decoded =
        decode_indices(&parsed.codes, spec.min_code_size, width, height).expect("stream decodes");
    assert_eq!(decoded.len(), cells.len());
    for (at, (&symbol, &cell)) in decoded.iter().zip(cells).enumerate() {
        let colour_ok = cell & lzw::HAS_COLOUR != 0 && cell as u8 == symbol;
        let t_ok = cell & lzw::T_OK != 0 && symbol == spec.t_symbol;
        assert!(
            colour_ok || t_ok,
            "pixel {at}: decoded {symbol}, cell {cell:#x}"
        );
    }
    // The bit count the parse reports is what the packer writes.
    let packed = lzw::pack(&parsed.codes, spec.min_code_size);
    assert_eq!(packed.len() as u64, parsed.bits.div_ceil(8));
    parsed
}

use std::path::PathBuf;

use crate::animation::{Animation, DecodeLimits, Px};
use crate::lzw::{Alt, ClearPolicy, HAS_COLOUR};

/// Synthetic GIFs bundled with this crate.
pub(crate) fn repository_gifs() -> Vec<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut paths = Vec::new();
    for (directory, animated_only, required) in [(manifest.join("tests/fixtures"), false, true)] {
        let entries = match std::fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if !required && error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => panic!("cannot read {}: {error}", directory.display()),
        };
        for entry in entries {
            let entry = entry.expect("fixture directory entry");
            let path = entry.path();
            let animated = entry
                .file_name()
                .to_string_lossy()
                .starts_with("animated-gif-");
            if path.extension().is_some_and(|e| e == "gif") && (!animated_only || animated) {
                paths.push(path);
            }
        }
    }
    paths.sort();
    assert!(paths.len() >= 8, "fixtures are missing: {paths:?}");
    paths
}

/// What a viewer sees centisecond by centisecond: each frame repeated for its played delay.
pub(crate) fn timeline(animation: &Animation) -> Vec<Vec<Px>> {
    let mut moments = Vec::new();
    for index in 0..animation.frame_count() {
        let (pixels, delay) = animation.frame(index).unwrap();
        for _ in 0..delay.centiseconds() {
            moments.push(pixels.to_vec());
        }
    }
    moments
}

/// Asserts two animations play the same: canvas, repeat, and every centisecond.
pub(crate) fn assert_same_playback(a: &Animation, b: &Animation) {
    assert_eq!(a.canvas(), b.canvas());
    assert_eq!(a.repeat(), b.repeat());
    let (ta, tb) = (timeline(a), timeline(b));
    assert_eq!(ta.len(), tb.len(), "played durations differ");
    for (moment, (x, y)) in ta.iter().zip(&tb).enumerate() {
        assert!(x == y, "pictures differ at {moment} cs");
    }
}

pub(crate) fn decode(bytes: &[u8]) -> Animation {
    Animation::decode(bytes, DecodeLimits::default()).expect("decodes")
}

fn random_table(rng: &mut Rng, len: usize) -> Vec<[u8; 3]> {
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

/// A random GIF file as an exporter that uses everything might write it: frames at random
/// rectangles (sometimes reaching past the canvas), global and local tables, transparent
/// indices (sometimes past their table), every disposal, delays 0/1/2 and longer, indices past
/// the table, and extension blocks.
pub(crate) fn random_gif(rng: &mut Rng) -> Vec<u8> {
    let width = 1 + rng.below(36) as u16;
    let height = 1 + rng.below(28) as u16;
    // Few colours make runs and repeated pictures likely; many exercise the 256 limit.
    let palette_size = [2usize, 3, 4, 16, 17, 100, 255, 256][rng.below(8) as usize];
    let global = rng.chance(60).then(|| random_table(rng, palette_size));
    let repeat = match rng.below(4) {
        0 => Repeat::Once,
        1 => Repeat::Infinite,
        _ => Repeat::Times(1 + rng.below(5) as u16),
    };
    let mut blocks = Vec::new();
    if rng.chance(40) {
        blocks.push(Block {
            kind: crate::BlockKind::Comment,
            bytes: [&[0x21u8, 0xfe, 5][..], b"hello", &[0]].concat(),
        });
    }
    if rng.chance(30) {
        let mut bytes = vec![0x21, 0xff, 11];
        bytes.extend_from_slice(b"TESTAPP1.0");
        bytes.push(0);
        bytes.extend_from_slice(&[2, 7, 7, 0]);
        blocks.push(Block {
            kind: crate::BlockKind::App {
                id: *b"TESTAPP1.0\0",
            },
            bytes,
        });
    }

    let mut frames = Vec::new();
    let count = 1 + rng.below(8);
    for _ in 0..count {
        let x = rng.below(u64::from(width)) as u16;
        let y = rng.below(u64::from(height)) as u16;
        let reach = if rng.chance(10) { 3 } else { 0 };
        let w = 1 + rng.below(u64::from(width - x) + reach) as u16;
        let h = 1 + rng.below(u64::from(height - y) + reach) as u16;
        let local = (global.is_none() || rng.chance(40)).then(|| {
            let len = [2usize, 3, 5, 16, 40, 255, 256][rng.below(7) as usize];
            random_table(rng, len)
        });
        let table_len = local.as_ref().or(global.as_ref()).map_or(0, Vec::len);
        let transparent = rng.chance(50).then(|| {
            if rng.chance(80) {
                rng.below(table_len as u64) as u8
            } else {
                rng.below(256) as u8
            }
        });
        let reach_past_table = if rng.chance(15) { 3 } else { 0 };
        let usable = (table_len as u64 + reach_past_table).min(256);
        let mut indices = Vec::with_capacity(usize::from(w) * usize::from(h));
        let mut current = 0u8;
        for _ in 0..usize::from(w) * usize::from(h) {
            if rng.chance(35) {
                current = match transparent {
                    Some(t) if rng.chance(25) => t,
                    _ => rng.below(usable) as u8,
                };
            }
            indices.push(current);
        }
        let highest = indices
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(transparent.unwrap_or(0));
        let min_code_size =
            crate::lzw::min_code_size(usize::from(highest) + 1 + rng.below(2) as usize).min(8);
        let cells: Vec<u16> = indices.iter().map(|&i| HAS_COLOUR | u16::from(i)).collect();
        let spec = ParseSpec {
            min_code_size,
            t_symbol: 0,
            alt: Alt::ColourOnly,
            clear: ClearPolicy::Eager,
        };
        let parsed = lzw::parse(&cells, &spec, &mut Trie::new()).expect("legal");
        frames.push(OutFrame {
            rect: Rect { x, y, w, h },
            delay: PlayedDelay::from_centiseconds([0u16, 1, 2, 3, 7, 10][rng.below(6) as usize]),
            disposal: [Disposal::Keep, Disposal::Background, Disposal::Previous]
                [rng.below(3) as usize],
            transparent,
            local,
            min_code_size,
            data: lzw::pack(&parsed.codes, min_code_size),
        });
    }
    // The writer normalises delays to what browsers play, so a random file with delay 0 or 1 is
    // written by hand-patching the control extensions afterwards.
    let layout = Layout {
        canvas: (width, height),
        repeat,
        blocks: &blocks,
        global: global.as_deref(),
    };
    let mut bytes = write::write(&layout, &frames);
    patch_raw_delays(&mut bytes, rng);
    bytes
}

/// Rewrites the delay of some control extensions to 0 or 1 cs, which a file may hold and the
/// writer never produces.
fn patch_raw_delays(bytes: &mut [u8], rng: &mut Rng) {
    let mut at = 0;
    while at + 8 <= bytes.len() {
        if bytes[at..at + 3] == [0x21, 0xf9, 4] && bytes[at + 7] == 0 {
            if rng.chance(40) {
                bytes[at + 4..at + 6].copy_from_slice(&(rng.below(2) as u16).to_le_bytes());
            }
            at += 8;
        } else {
            at += 1;
        }
    }
}

/// A random animation from the builder: a few dozen colours, some transparency, changes
/// confined to small patches, and repeated pictures.
pub(crate) fn random_animation(rng: &mut Rng) -> Animation {
    let width = 1 + rng.below(48) as u16;
    let height = 1 + rng.below(32) as u16;
    let palette: Vec<Px> = (0..2 + rng.below(40))
        .map(|_| {
            Px::opaque(
                rng.below(256) as u8,
                rng.below(256) as u8,
                rng.below(256) as u8,
            )
        })
        .collect();
    let mut builder = Animation::builder(width, height).repeat(Repeat::Infinite);
    let mut canvas = vec![Px::TRANSPARENT; usize::from(width) * usize::from(height)];
    for _ in 0..1 + rng.below(10) {
        if rng.chance(70) {
            // A patch of new content, possibly turning pixels transparent.
            let px = rng.below(u64::from(width)) as usize;
            let py = rng.below(u64::from(height)) as usize;
            let pw = 1 + rng.below(u64::from(width)) as usize;
            let ph = 1 + rng.below(u64::from(height)) as usize;
            for y in py..(py + ph).min(usize::from(height)) {
                for x in px..(px + pw).min(usize::from(width)) {
                    if rng.chance(70) {
                        canvas[y * usize::from(width) + x] = if rng.chance(25) {
                            Px::TRANSPARENT
                        } else {
                            palette[rng.below(palette.len() as u64) as usize]
                        };
                    }
                }
            }
        }
        let delay = PlayedDelay::from_centiseconds([0u16, 1, 2, 3, 50][rng.below(5) as usize]);
        builder.push_pixels(canvas.clone(), delay).unwrap();
    }
    builder.finish().unwrap()
}
