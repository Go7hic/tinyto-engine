//! Storing a source frame as the source file stored it: its rectangle, its colour table, its
//! transparent index and its disposal, with only the LZW stream new.
//!
//! This is Exact's way out when the frame it planned itself cannot be stored (it needs more than
//! 256 colours) and an alternative to a plan that loses on bytes. It is only legal while the
//! screen is what the source file would have had at this frame: the replayed frame is drawn on
//! the actual screen and has to produce the target, and the screen it leaves has to let the next
//! frame be drawn. Both are checked, never assumed.

use crate::animation::{Animation, PlayedDelay, Px};
use crate::lzw::{HAS_COLOUR, T_OK};
use crate::screen::Screen;
use crate::source::{Disposal, SourceStructure};
use crate::write::{table_bits, table_bytes, OutFrame};
use crate::Compat;

use super::frame::{best_parse, Scratch, Variant};
use super::geometry::store_cost;
use super::table::{ColourGroup, GlobalTable, Usage, WordMap};
use super::Halt;
use crate::lzw;

pub(super) struct Replayed {
    pub frame: OutFrame,
    pub after: Screen,
}

pub(super) struct ReplayRequest<'a> {
    pub structure: &'a SourceStructure,
    pub index: usize,
    pub screen: &'a Screen,
    pub target: &'a [Px],
    /// The next frame to be shown, to check it can be drawn after this one.
    pub next: Option<&'a [Px]>,
    pub delay: PlayedDelay,
    pub width: usize,
    /// The frame covers less than the canvas and comes first.
    pub cropped_first: bool,
    pub compat: Compat,
}

pub(super) fn replay(req: &ReplayRequest<'_>, scratch: &mut Scratch) -> Option<Replayed> {
    let source = &req.structure.frames[req.index];
    if req.compat == Compat::Conservative && source.disposal == Disposal::Previous {
        return None;
    }
    let source_table = req.structure.table_of(source);
    let mut after = req.screen.clone();
    after.draw(
        source.rect,
        &source.indices,
        source_table,
        source.transparent,
        source.disposal,
    );
    if after.canvas() != req.target {
        return None;
    }
    after.dispose(source.rect, source.disposal);
    if let Some(next) = req.next {
        store_cost(next, after.canvas(), req.width)?;
    }

    let mut table = source_table.to_vec();
    let mut transparent = source.transparent;
    if transparent.is_none() && (source.disposal == Disposal::Background || req.cropped_first) {
        // The writer rules want an index even if no pixel uses it; add one if the table has room.
        if table.len() < 256 {
            transparent = Some(table.len() as u8);
            table.push([0, 0, 0]);
        }
    }
    let highest = source
        .indices
        .iter()
        .copied()
        .max()
        .map_or(0, usize::from)
        .max(transparent.map_or(0, usize::from));
    table.truncate(highest + 1);

    let rect = source.rect;
    let cells = &mut scratch.cells;
    cells.clear();
    let mut both = 0usize;
    let mut at = 0usize;
    for y in rect.rows() {
        let row = y * req.width;
        for x in rect.left()..rect.right() {
            let index = source.indices[at];
            at += 1;
            let cell = if Some(index) == transparent {
                T_OK
            } else {
                let mut cell = HAS_COLOUR | u16::from(index);
                if transparent.is_some() && req.screen.canvas()[row + x] == req.target[row + x] {
                    cell |= T_OK;
                    both += 1;
                }
                cell
            };
            cells.push(cell);
        }
    }

    let min_code_size = lzw::min_code_size(table.len());
    let variant = Variant {
        min_code_size,
        forced_min_code_size: min_code_size,
        local: Some(table),
        symbols: Vec::new(),
        t: transparent,
    };
    let best = best_parse(req.compat, &variant, both, scratch)?;
    Some(Replayed {
        frame: OutFrame {
            rect,
            delay: req.delay,
            disposal: source.disposal,
            transparent: best.t,
            local: best.local,
            min_code_size: best.min_code_size,
            data: lzw::pack(&best.codes, best.min_code_size),
        },
        after,
    })
}

/// Share a measured prefix of one palette after a complete source-graph replay.
/// Trials retain every original literal write and disposal. Only one trial frame
/// is retained at a time; selected frames are packed again after pricing the header.
pub(super) fn share_tables(
    source: &Animation,
    steps: &[super::Step],
    frames: &mut [OutFrame],
    settings: &super::Settings<'_>,
    scratch: &mut Scratch,
) -> Result<Option<GlobalTable>, Halt> {
    let compat = settings.compat;
    let stop = settings.stop;
    let structure = source.structure().expect("source replay has stored frames");
    debug_assert_eq!(frames.len(), steps.len());
    let mut usage: WordMap<Usage> = WordMap::default();
    let mut groups: Vec<ColourGroup> = Vec::new();
    for (step, output) in steps.iter().zip(frames.iter()) {
        let frame = &structure.frames[step.first];
        if stop.is_some_and(|s| s.should_stop()) {
            return Err(Halt::Stopped);
        }
        let mut counts = [0u64; 256];
        for &index in &frame.indices {
            if Some(index) != frame.transparent {
                counts[usize::from(index)] += 1;
            }
        }
        let mut drawn: WordMap<u64> = WordMap::default();
        for (colour, count) in structure.table_of(frame).iter().zip(counts) {
            if count > 0 {
                *drawn.entry(Px::rgb(*colour).bits()).or_default() += count;
            }
        }
        // Keep the speculative census bounded independently of canvas size.
        if steps.len() <= 256 && !drawn.is_empty() && drawn.len() <= 255 {
            let mut colours: Vec<_> = drawn.keys().copied().collect();
            colours.sort_unstable();
            let bytes = output.local.as_ref().map_or(0, |t| table_bytes(t.len())) as u64;
            if let Some(group) = groups.iter_mut().find(|g| g.colours == colours) {
                group.bytes += bytes;
            } else {
                groups.push(ColourGroup { colours, bytes });
            }
        }
        for (colour, pixels) in drawn {
            // This is an optional storage trial. Bound its census before sorting
            // a very large colour book; the complete local replay remains valid.
            if usage.len() == 1 << 16 && !usage.contains_key(&colour) {
                return Ok(None);
            }
            let entry = usage.entry(colour).or_default();
            entry.frames += 1;
            entry.pixels += pixels;
        }
    }
    let grouped = GlobalTable::for_groups(&groups, &usage);
    #[cfg(test)]
    let grouped = grouped.filter(|_| !settings.no_grouped_replay);
    let popular = GlobalTable::new(&usage).unwrap_or_else(|| GlobalTable {
        colours: Vec::new(),
        index: WordMap::default(),
    });
    drop(groups);
    drop(usage);
    let popular = transparent_table(popular);
    let grouped = grouped.map(transparent_table);
    let duplicate = grouped
        .as_ref()
        .is_some_and(|g| g.colours == popular.colours);
    let mut winner = price_table(source, steps, frames, &popular, settings, scratch)?
        .map(|price| (popular, price));
    if let Some(grouped) = grouped {
        // A second order is useful only when the candidate differs. A failed
        // popularity trial is still a valid all-local incumbent with zero gain.
        if !duplicate {
            if let Some(price) = price_table(source, steps, frames, &grouped, settings, scratch)? {
                if winner
                    .as_ref()
                    .is_none_or(|(_, old)| price.saved > old.saved)
                {
                    winner = Some((grouped, price));
                }
            }
        }
    }
    let Some((mut global, price)) = winner else {
        return Ok(None);
    };
    let limit = 1 << price.bits;
    let mut coder = GlobalCoder::new(structure, &global, compat, scratch);
    coder.cache = price.cache;
    coder.cached_bytes = price.cached_bytes;
    for (index, frame) in frames.iter_mut().enumerate() {
        if stop.is_some_and(|s| s.should_stop()) {
            return Err(Halt::Stopped);
        }
        let required = needs_global(index, frame, source.canvas());
        if let Some((trial, _)) = coder.frame(steps[index].first, limit, frame) {
            if trial.wire_len() < frame.wire_len() || required {
                *frame = trial;
            }
        } else if required {
            return Err(Halt::Stuck {
                frame: index,
                colours: 0,
            });
        }
    }
    global.colours.truncate(limit);
    Ok(Some(global))
}

fn transparent_table(mut global: GlobalTable) -> GlobalTable {
    // Opaque black keeps its own slot; zero always has the transparent role.
    global.colours.truncate(255);
    global.colours.insert(0, [0, 0, 0]);
    global.index.clear();
    for (slot, &colour) in global.colours.iter().enumerate().skip(1) {
        global.index.insert(Px::rgb(colour).bits(), slot as u8);
    }
    global
}

struct TablePrice {
    bits: usize,
    saved: i128,
    cache: std::collections::HashMap<Vec<u16>, Packed>,
    cached_bytes: usize,
}

fn price_table(
    source: &Animation,
    steps: &[super::Step],
    frames: &[OutFrame],
    global: &GlobalTable,
    settings: &super::Settings<'_>,
    scratch: &mut Scratch,
) -> Result<Option<TablePrice>, Halt> {
    let structure = source.structure().expect("source replay has stored frames");
    let compat = settings.compat;
    let stop = settings.stop;
    let largest = usize::from(table_bits(global.colours.len()));
    let mut net = [0i128; 9];
    let mut possible = [true; 9];
    for (bits, value) in net.iter_mut().enumerate().take(largest + 1).skip(1) {
        *value = -(table_bytes(1 << bits) as i128);
    }
    let mut coder = GlobalCoder::new(structure, global, compat, scratch);
    for (index, frame) in frames.iter().enumerate() {
        if stop.is_some_and(|s| s.should_stop()) {
            return Err(Halt::Stopped);
        }
        let required = needs_global(index, frame, source.canvas());
        let trial = coder.frame(steps[index].first, 256, frame);
        for bits in 1..=largest {
            match &trial {
                Some((encoded, highest)) if *highest < 1 << bits => {
                    let saved = frame.wire_len() as i128 - encoded.wire_len() as i128;
                    if saved > 0 || required {
                        net[bits] += saved;
                    }
                }
                _ if required => possible[bits] = false,
                _ => {}
            }
        }
    }
    let mut best = None;
    let mut saved = 0;
    for bits in 1..=largest {
        if possible[bits] && net[bits] > saved {
            best = Some(bits);
            saved = net[bits];
        }
    }
    Ok(best.map(|bits| TablePrice {
        bits,
        saved,
        cache: coder.cache,
        cached_bytes: coder.cached_bytes,
    }))
}

fn needs_global(index: usize, frame: &OutFrame, canvas: (u16, u16)) -> bool {
    frame.transparent != Some(0)
        && (frame.disposal == Disposal::Background
            || (index == 0
                && (frame.transparent.is_some()
                    || frame.rect != crate::source::Rect::full(canvas.0, canvas.1))))
}

struct Packed {
    min_code_size: u8,
    data: Vec<u8>,
}

/// Palette, transparent role and parse policy stay fixed for this sharing trial.
/// Keys retain the complete normalized cells, never only a probabilistic hash.
struct GlobalCoder<'a> {
    structure: &'a SourceStructure,
    global: &'a GlobalTable,
    compat: Compat,
    scratch: &'a mut Scratch,
    cache: std::collections::HashMap<Vec<u16>, Packed>,
    cached_bytes: usize,
    #[cfg(test)]
    hits: usize,
}

impl<'a> GlobalCoder<'a> {
    fn new(
        structure: &'a SourceStructure,
        global: &'a GlobalTable,
        compat: Compat,
        scratch: &'a mut Scratch,
    ) -> Self {
        Self {
            structure,
            global,
            compat,
            scratch,
            cache: std::collections::HashMap::new(),
            cached_bytes: 0,
            #[cfg(test)]
            hits: 0,
        }
    }

    fn frame(
        &mut self,
        index: usize,
        limit: usize,
        original: &OutFrame,
    ) -> Option<(OutFrame, usize)> {
        // Replacing an equal table needs no new parse. Transparency's RGB is
        // irrelevant, but opaque slots, including black, must match exactly.
        if let Some(local) = &original.local {
            if original.transparent == Some(0)
                && local.len() <= limit.min(self.global.colours.len())
                && local[1..] == self.global.colours[1..local.len()]
            {
                return Some((
                    self.output(original, original.min_code_size, original.data.clone()),
                    local.len() - 1,
                ));
            }
        }
        let source = &self.structure.frames[index];
        let mut symbols = [None; 256];
        for (symbol, &colour) in symbols.iter_mut().zip(self.structure.table_of(source)) {
            *symbol = self.global.index.get(&Px::rgb(colour).bits()).copied();
        }
        let mut highest = 0;
        self.scratch.cells.clear();
        for &index in &source.indices {
            self.scratch
                .cells
                .push(if Some(index) == source.transparent {
                    T_OK
                } else {
                    let symbol = symbols[usize::from(index)]?;
                    if usize::from(symbol) >= limit {
                        return None;
                    }
                    highest = highest.max(usize::from(symbol));
                    HAS_COLOUR | u16::from(symbol)
                });
        }
        let cacheable = self.scratch.cells.len() <= 4096;
        if let Some(packed) = cacheable
            .then(|| self.cache.get(self.scratch.cells.as_slice()))
            .flatten()
        {
            let min_code_size = packed.min_code_size;
            let data = packed.data.clone();
            #[cfg(test)]
            {
                // Exercise fresh dictionary initialization even on cache hits.
                let fresh = self.pack(highest)?;
                assert_eq!(fresh.min_code_size, min_code_size);
                assert_eq!(fresh.data, data);
                self.hits += 1;
            }
            return Some((self.output(original, min_code_size, data), highest));
        }
        let packed = self.pack(highest)?;
        let output = self.output(original, packed.min_code_size, packed.data.clone());
        if cacheable {
            // Includes generous bucket/entry overhead; the optional cache cannot
            // grow with an animation's frame count or full-sized frame pixels.
            let cost = self.scratch.cells.len() * 2 + packed.data.len() + 128;
            if self.cache.len() == 256 || self.cached_bytes + cost > 512 << 10 {
                self.cache.clear();
                self.cached_bytes = 0;
            }
            self.cache.insert(self.scratch.cells.clone(), packed);
            self.cached_bytes += cost;
        }
        Some((output, highest))
    }

    fn pack(&mut self, highest: usize) -> Option<Packed> {
        let min_code_size = lzw::min_code_size(highest + 1);
        let variant = Variant {
            min_code_size,
            forced_min_code_size: min_code_size,
            local: None,
            symbols: Vec::new(),
            t: Some(0),
        };
        let best = best_parse(self.compat, &variant, 0, self.scratch)?;
        Some(Packed {
            min_code_size: best.min_code_size,
            data: lzw::pack(&best.codes, best.min_code_size),
        })
    }

    fn output(&self, original: &OutFrame, min_code_size: u8, data: Vec<u8>) -> OutFrame {
        OutFrame {
            rect: original.rect,
            delay: original.delay,
            disposal: original.disposal,
            transparent: Some(0),
            local: None,
            min_code_size,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DecodeLimits, Fidelity, Options};

    #[test]
    fn grouped_tables_reduce_complete_files_without_changing_playback() {
        use crate::source::Rect;
        use crate::write::Layout;
        let indices: Vec<_> = (0..100u8).collect();
        let packed = lzw::FixedReparse::new().pack(&indices, 127, 7, lzw::ClearPolicy::Never);
        let frames: Vec<_> = (0..12)
            .map(|i| OutFrame {
                rect: Rect::full(20, 5),
                delay: PlayedDelay::from_centiseconds(3 + i),
                disposal: Disposal::Keep,
                transparent: None,
                local: Some(
                    (0..100u16)
                        .map(|c| {
                            let n = 4 * c + i % 4;
                            [n as u8, (n >> 8) as u8, 80]
                        })
                        .collect(),
                ),
                min_code_size: 7,
                data: packed.clone(),
            })
            .collect();
        for repeat in [
            crate::Repeat::Once,
            crate::Repeat::Infinite,
            crate::Repeat::Times(2),
        ] {
            let input = crate::write::write(
                &Layout {
                    canvas: (20, 5),
                    repeat,
                    blocks: &[],
                    global: None,
                },
                &frames,
            );
            let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
            for compat in [Compat::Default, Compat::Conservative] {
                let mut settings = super::super::Settings::new(compat, None);
                settings.no_grouped_replay = true;
                let before = super::super::encode(&source, &[], &settings).unwrap();
                settings.no_grouped_replay = false;
                let after = super::super::encode(&source, &[], &settings).unwrap();
                assert!(
                    after.len() < before.len(),
                    "{} >= {}",
                    after.len(),
                    before.len()
                );
                crate::verify::check(&after, &source, &[]).unwrap();
                crate::testutil::assert_same_playback(&source, &crate::testutil::decode(&after));
                eprintln!(
                    "grouped palette: {compat:?} {repeat:?} {} -> {}",
                    before.len(),
                    after.len()
                );
            }
        }
    }

    #[test]
    fn shared_payload_cache_keeps_symbols_exact_and_controls_separate() {
        use crate::source::{Rect, SourceFrame};
        use crate::write::Layout;

        let colours: Vec<_> = (0u8..=255)
            .map(|x| [x, x.wrapping_mul(17), x.wrapping_mul(41)])
            .collect();
        let index = colours
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, &rgb)| (Px::rgb(rgb).bits(), i as u8))
            .collect();
        let global = GlobalTable {
            colours: colours.clone(),
            index,
        };
        let mut state = 17u32;
        let mut pattern = || {
            (0..4096)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u8
                })
                .collect::<Vec<_>>()
        };
        let first = pattern();
        let mut frames = Vec::new();
        for i in 0..72 {
            let mut indices = if i < 2 { first.clone() } else { pattern() };
            let mut table = colours.clone();
            if i == 1 {
                table[1..].reverse();
                for symbol in &mut indices {
                    if *symbol != 0 {
                        *symbol = (256 - u16::from(*symbol)) as u8;
                    }
                }
            }
            frames.push(SourceFrame {
                rect: Rect {
                    x: (i % 3) * 64,
                    y: 0,
                    w: 64,
                    h: 64,
                },
                indices: indices.into_boxed_slice(),
                table: Some(table.into_boxed_slice()),
                transparent: Some(0),
                disposal: [Disposal::Keep, Disposal::Background, Disposal::Previous]
                    [usize::from(i % 3)],
            });
        }
        let structure = SourceStructure {
            global: None,
            frames,
            original: None,
        };
        let mut scratch = Scratch::new();
        let mut coder = GlobalCoder::new(&structure, &global, Compat::Default, &mut scratch);
        let mut output = Vec::new();
        for (i, source) in structure.frames.iter().enumerate() {
            let controls = OutFrame {
                rect: source.rect,
                delay: PlayedDelay::from_centiseconds(10 + i as u16),
                disposal: source.disposal,
                transparent: Some(0),
                local: None,
                min_code_size: 2,
                data: Vec::new(),
            };
            let (frame, highest) = coder.frame(i, 256, &controls).unwrap();
            assert_eq!(highest, 255);
            assert_eq!(frame.min_code_size, 8);
            assert!(
                frame.data.len() > 4096,
                "random symbols exercise dictionary fill"
            );
            assert_eq!(frame.rect, controls.rect);
            assert_eq!(frame.delay, controls.delay);
            assert_eq!(frame.disposal, controls.disposal);
            assert!(coder.cache.len() <= 256 && coder.cached_bytes <= 512 << 10);
            output.push(frame);
        }
        assert_eq!(coder.hits, 1);
        assert!(
            coder.cache.len() < structure.frames.len(),
            "byte budget evicted entries"
        );
        assert_eq!(output[0].data, output[1].data);
        assert_ne!(output[0].data, output[2].data);
        let bytes = crate::write::write(
            &Layout {
                canvas: (192, 64),
                repeat: crate::Repeat::Infinite,
                blocks: &[],
                global: Some(&colours),
            },
            &output,
        );
        let mut decoder = gif::DecodeOptions::new()
            .read_info(bytes.as_slice())
            .unwrap();
        for (i, expected) in output.iter().enumerate() {
            let decoded = decoder.read_next_frame().unwrap().unwrap();
            assert_eq!(decoded.left, expected.rect.x);
            assert_eq!(decoded.delay, expected.delay.centiseconds());
            assert_eq!(decoded.dispose as u8, expected.disposal.code());
            let source = &structure.frames[i];
            let cells: Vec<_> = source
                .indices
                .iter()
                .map(|&s| {
                    if s == 0 {
                        0
                    } else {
                        global.index[&Px::rgb(structure.table_of(source)[usize::from(s)]).bits()]
                    }
                })
                .collect();
            assert_eq!(decoded.buffer.as_ref(), cells);
        }
        assert!(decoder.read_next_frame().unwrap().is_none());
    }

    #[test]
    fn a_global_header_must_pay_for_itself() {
        let mut builder = Animation::builder(8, 8);
        builder
            .push_pixels(
                vec![Px::opaque(0, 0, 0); 64],
                PlayedDelay::from_centiseconds(10),
            )
            .unwrap();
        let input = crate::encode(&builder.finish().unwrap(), &Options::new(Fidelity::Exact))
            .unwrap()
            .bytes;
        let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
        let mut settings = super::super::Settings::new(Compat::Default, None);
        settings.force_transcode = true;
        let shared = super::super::encode(&source, &[], &settings).unwrap();
        settings.no_shared_replay = true;
        let local = super::super::encode(&source, &[], &settings).unwrap();
        assert_eq!(shared, local);
        let decoder = gif::DecodeOptions::new()
            .read_info(shared.as_slice())
            .unwrap();
        assert!(decoder.global_palette().is_none());
    }
}
