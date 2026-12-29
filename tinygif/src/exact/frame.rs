//! Storing one frame: given the rectangle and disposal the planner chose, find the smallest
//! way to write it.
//!
//! The choices that are made by measuring real bytes, not by a rule:
//!
//! - the table: the global one (when it holds every colour the frame must draw) or a table of
//!   the frame's own;
//! - the transparent index: none, or one (an index the frame's colours leave free in the global
//!   table, the next slot of a local one). A frame that never needs it still carries one when
//!   the writer rules say so (`force_t`);
//! - the symbols: `TOnly` and `ColourOnly` are the two variants `gif_lossless.rs` always tried
//!   (unchanged pixels left transparent, or drawn whole); `Both` lets the parse use either
//!   wherever that extends a match;
//! - when the dictionary fills, which clear policy.
//!
//! The minimum code size is fixed before any parse from the largest index the frame can use
//! (colours in the table and T). A frame that draws only low entries of a big global table has
//! a small code size, which is why the global table is ordered by use.

use crate::animation::{PlayedDelay, Px};
use crate::lzw::{self, Alt, ClearPolicy, ParseSpec, Prefer, Trie, HAS_COLOUR, T_OK};
use crate::source::{Disposal, Rect};
use crate::write::{table_bits, table_bytes, OutFrame};
use crate::Compat;

use super::table::{GlobalTable, WordMap};

pub(super) struct Scratch {
    trie: Trie,
    pub cells: Vec<u16>,
    #[cfg(test)]
    check_equivalent: bool,
    #[cfg(test)]
    equivalent_skips: usize,
    #[cfg(test)]
    force_fresh: bool,
}

impl Scratch {
    pub(super) fn new() -> Self {
        Scratch {
            trie: Trie::new(),
            cells: Vec::new(),
            #[cfg(test)]
            check_equivalent: false,
            #[cfg(test)]
            equivalent_skips: 0,
            #[cfg(test)]
            force_fresh: false,
        }
    }
}

pub(super) struct FrameRequest<'a> {
    /// The canvas the frame must leave on screen, and the canvas it draws over.
    pub target: &'a [Px],
    pub screen: &'a [Px],
    pub width: usize,
    pub rect: Rect,
    pub disposal: Disposal,
    pub delay: PlayedDelay,
    /// The frame must carry a transparent index even if no pixel uses it.
    pub force_t: bool,
    pub global: Option<&'a GlobalTable>,
    pub compat: Compat,
}

pub(super) struct Encoded {
    pub frame: OutFrame,
    pub uses_global: bool,
    /// Bytes the frame takes in the file.
    pub wire: usize,
}

pub(super) fn copy_encoded(encoded: &Encoded) -> Encoded {
    let frame = &encoded.frame;
    Encoded {
        frame: OutFrame {
            rect: frame.rect,
            delay: frame.delay,
            disposal: frame.disposal,
            transparent: frame.transparent,
            local: frame.local.clone(),
            min_code_size: frame.min_code_size,
            data: frame.data.clone(),
        },
        uses_global: encoded.uses_global,
        wire: encoded.wire,
    }
}

/// No table holds what the frame must draw: it needs this many colours.
#[derive(Debug)]
pub(super) struct Infeasible {
    pub colours: u32,
}

/// One opaque colour of the rectangle and how it is drawn.
struct Stat {
    bits: u32,
    /// Pixels of this colour in the rectangle.
    total: u32,
    /// Of those, pixels where the screen differs, so the colour has to be drawn.
    must: u32,
}

/// What the rectangle holds, by colour.
struct Region {
    /// Most used colour first.
    stats: Vec<Stat>,
    index: WordMap<u16>,
    /// Some pixel is transparent in the target: the frame must have a transparent index.
    must_t: bool,
    /// Some pixel could be drawn as T instead of its colour, or is transparent.
    t_ok_any: bool,
}

/// None when a pixel turns transparent: no frame can draw that.
fn survey(req: &FrameRequest<'_>) -> Option<Region> {
    let mut index: WordMap<u16> = WordMap::default();
    let mut stats: Vec<Stat> = Vec::new();
    let (mut must_t, mut t_ok_any) = (false, false);
    let mut last = (0u32, usize::MAX);
    for y in req.rect.rows() {
        let row = y * req.width;
        for x in req.rect.left()..req.rect.right() {
            let (target, screen) = (req.target[row + x], req.screen[row + x]);
            if target.is_transparent() {
                if !screen.is_transparent() {
                    return None;
                }
                must_t = true;
                t_ok_any = true;
                continue;
            }
            let bits = target.bits();
            let slot = if last.0 == bits && last.1 != usize::MAX {
                last.1
            } else {
                let slot = *index.entry(bits).or_insert_with(|| {
                    stats.push(Stat {
                        bits,
                        total: 0,
                        must: 0,
                    });
                    (stats.len() - 1) as u16
                });
                last = (bits, usize::from(slot));
                usize::from(slot)
            };
            stats[slot].total += 1;
            if screen == target {
                t_ok_any = true;
            } else {
                stats[slot].must += 1;
            }
        }
    }
    stats.sort_unstable_by(|a, b| b.total.cmp(&a.total).then(a.bits.cmp(&b.bits)));
    index.clear();
    index.extend(
        stats
            .iter()
            .enumerate()
            .map(|(slot, s)| (s.bits, slot as u16)),
    );
    Some(Region {
        stats,
        index,
        must_t,
        t_ok_any,
    })
}

/// A covered global palette can prepare exactly the ordinary estimate's cells in one scan.
/// Err asks for the full survey; Ok(None) proves the frame itself cannot be stored.
fn estimate_indexed(
    req: &FrameRequest<'_>,
    global: &GlobalTable,
    scratch: &mut Scratch,
) -> Result<Option<usize>, ()> {
    let mut used = [false; 256];
    let mut highest = 0usize;
    let mut with_t = req.force_t;
    let mut both = 0usize;
    let mut last = (0u32, 0u8);
    scratch.cells.clear();
    scratch.cells.reserve(req.rect.area());
    for y in req.rect.rows() {
        let row = y * req.width;
        for x in req.rect.left()..req.rect.right() {
            let (target, screen) = (req.target[row + x], req.screen[row + x]);
            if target.is_transparent() {
                if !screen.is_transparent() {
                    return Ok(None);
                }
                with_t = true;
                scratch.cells.push(T_OK);
                continue;
            }
            let bits = target.bits();
            if last.0 != bits {
                last = (bits, *global.index.get(&bits).ok_or(())?);
            }
            let symbol = usize::from(last.1);
            used[symbol] = true;
            highest = highest.max(symbol);
            let mut cell = HAS_COLOUR | u16::from(last.1);
            if target == screen {
                with_t = true;
                both += 1;
                cell |= T_OK;
            }
            scratch.cells.push(cell);
        }
    }
    let t = if with_t {
        let size = 1usize << table_bits(global.colours.len());
        // No unused global slot: the ordinary survey may still fit a local table.
        let symbol = (0..size).find(|&slot| !used[slot]).ok_or(())?;
        highest = highest.max(symbol);
        symbol as u8
    } else {
        0
    };
    let spec = ParseSpec {
        min_code_size: lzw::min_code_size(highest + 1),
        t_symbol: t,
        alt: if with_t && both > 0 {
            Alt::Both(Prefer::T)
        } else {
            Alt::ColourOnly
        },
        clear: ClearPolicy::Eager,
    };
    let Scratch { trie, cells, .. } = scratch;
    Ok(lzw::parse(cells, &spec, trie).map(|parsed| wire_len(parsed.bits, 0)))
}

/// A table and a transparent index to write a frame with.
pub(super) struct Variant {
    /// The frame's own table, None for the global one.
    pub local: Option<Vec<[u8; 3]>>,
    /// The symbol of each colour of the region, None when the table lacks it (then every pixel
    /// of that colour must be drawn as T).
    pub symbols: Vec<Option<u8>>,
    pub t: Option<u8>,
    /// The minimum code size when every symbol of the variant may be used, and when only the
    /// colours that must be drawn (and T) may: the `TOnly` parse never draws the others, so its
    /// codes can start shorter.
    pub min_code_size: u8,
    pub forced_min_code_size: u8,
}

/// Literal renaming preserves matches, ties and clears when both widths and the legal
/// colour/T choices agree. Constructors keep present colour symbols distinct from T.
/// A fixed-size key avoids copying large region books; wider books take the full path.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ParseShape {
    min_code_size: u8,
    forced_min_code_size: u8,
    transparent: bool,
    colours: u16,
    available: [u64; 4],
}

impl ParseShape {
    fn of(variant: &Variant) -> Option<Self> {
        if variant.symbols.len() > 256 {
            return None;
        }
        let mut available = [0u64; 4];
        for (id, symbol) in variant.symbols.iter().enumerate() {
            if symbol.is_some() {
                available[id / 64] |= 1u64 << (id % 64);
            }
        }
        Some(Self {
            min_code_size: variant.min_code_size,
            forced_min_code_size: variant.forced_min_code_size,
            transparent: variant.t.is_some(),
            colours: variant.symbols.len() as u16,
            available,
        })
    }
}

fn own_table_bytes(variant: &Variant) -> usize {
    variant
        .local
        .as_ref()
        .map_or(0, |table| table_bytes(table.len()))
}

/// How the transparent index of a global-table frame is picked.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TIndex {
    /// An index no colour of the rectangle has.
    Free,
    /// The lowest index no colour that must be drawn has. Colours that only could be drawn as T
    /// and sit on that index lose their symbol (and are drawn as T), which can keep the code size
    /// down when the free indices are all high.
    Lowest,
}

fn global_variant(
    region: &Region,
    global: &GlobalTable,
    with_t: bool,
    pick: TIndex,
) -> Option<Variant> {
    let mut symbols: Vec<Option<u8>> = region
        .stats
        .iter()
        .map(|s| global.index.get(&s.bits).copied())
        .collect();
    if region
        .stats
        .iter()
        .zip(&symbols)
        .any(|(s, symbol)| s.must > 0 && symbol.is_none())
    {
        return None;
    }
    let t = if with_t {
        let size = 1usize << table_bits(global.colours.len());
        let mut used = [false; 256];
        for (s, symbol) in region.stats.iter().zip(&symbols) {
            if let Some(symbol) = symbol {
                if pick == TIndex::Free || s.must > 0 {
                    used[usize::from(*symbol)] = true;
                }
            }
        }
        let free = (0..size).find(|&i| !used[i])? as u8;
        for symbol in symbols.iter_mut() {
            if *symbol == Some(free) {
                *symbol = None;
            }
        }
        Some(free)
    } else if symbols.iter().any(Option::is_none) {
        return None;
    } else {
        None
    };
    let highest = |forced_only: bool| {
        region
            .stats
            .iter()
            .zip(&symbols)
            .filter(|(s, _)| !forced_only || s.must > 0)
            .filter_map(|(_, symbol)| symbol.map(usize::from))
            .chain(t.map(usize::from))
            .max()
    };
    Some(Variant {
        local: None,
        t,
        min_code_size: lzw::min_code_size(highest(false)? + 1),
        forced_min_code_size: lzw::min_code_size(highest(true).unwrap_or(0) + 1),
        symbols,
    })
}

/// A table of the frame's own: the colours of the rectangle most used first (all of them, or
/// only those that must be drawn when `forced_only`), then T.
fn local_variant(region: &Region, with_t: bool, forced_only: bool) -> Option<Variant> {
    let capacity = 256 - usize::from(with_t);
    let must = region.stats.iter().filter(|s| s.must > 0).count();
    if must > capacity {
        return None;
    }
    let mut room = if forced_only { 0 } else { capacity - must };
    let mut table = Vec::new();
    let mut symbols = Vec::with_capacity(region.stats.len());
    for s in &region.stats {
        let take = if s.must > 0 {
            true
        } else if room > 0 {
            room -= 1;
            true
        } else {
            false
        };
        if take {
            symbols.push(Some(table.len() as u8));
            table.push(super::table::rgb_of(s.bits));
        } else {
            symbols.push(None);
        }
    }
    if !with_t && symbols.iter().any(Option::is_none) {
        return None;
    }
    let t = with_t.then(|| {
        let t = table.len() as u8;
        table.push([0, 0, 0]);
        t
    });
    let min_code_size = lzw::min_code_size(table.len());
    Some(Variant {
        local: Some(table),
        symbols,
        t,
        min_code_size,
        forced_min_code_size: min_code_size,
    })
}

/// The cell of every pixel of the rectangle (see `lzw::HAS_COLOUR`), and how many pixels may
/// be drawn as either symbol. None when some pixel has no legal symbol in this variant.
fn fill_cells(
    req: &FrameRequest<'_>,
    region: &Region,
    variant: &Variant,
    cells: &mut Vec<u16>,
) -> Option<usize> {
    cells.clear();
    cells.reserve(req.rect.area());
    let mut both = 0usize;
    let mut last = (0u32, 0u16);
    for y in req.rect.rows() {
        let row = y * req.width;
        for x in req.rect.left()..req.rect.right() {
            let (target, screen) = (req.target[row + x], req.screen[row + x]);
            if target.is_transparent() {
                variant.t.as_ref()?;
                cells.push(T_OK);
                continue;
            }
            let bits = target.bits();
            if last.0 != bits {
                last = (bits, region.index[&bits]);
            }
            let mut cell = 0u16;
            if let Some(symbol) = variant.symbols[usize::from(last.1)] {
                cell |= HAS_COLOUR | u16::from(symbol);
            }
            if variant.t.is_some() && screen == target {
                cell |= T_OK;
            }
            if cell & HAS_COLOUR != 0 && cell & T_OK != 0 {
                both += 1;
            }
            if cell & (HAS_COLOUR | T_OK) == 0 {
                return None;
            }
            cells.push(cell);
        }
    }
    Some(both)
}

/// Bytes a frame takes in the file for `bits` of codes and a table of `table_entries` of its
/// own (0 for the global table).
fn wire_len(bits: u64, table_entries: usize) -> usize {
    let data = bits.div_ceil(8) as usize;
    8 + 10
        + if table_entries == 0 {
            0
        } else {
            table_bytes(table_entries)
        }
        + 1
        + data
        + data.div_ceil(255)
        + 1
}

pub(super) struct Best {
    pub wire: usize,
    pub codes: Vec<u16>,
    pub min_code_size: u8,
    pub t: Option<u8>,
    pub local: Option<Vec<[u8; 3]>>,
}

/// Parses with every symbol mode and keeps the shortest; then, if the dictionary filled, tries
/// the other clear policies on that mode.
pub(super) fn best_parse(
    compat: Compat,
    variant: &Variant,
    both: usize,
    scratch: &mut Scratch,
) -> Option<Best> {
    let modes: &[Alt] = if variant.t.is_none() || both == 0 {
        &[Alt::ColourOnly]
    } else {
        &[
            Alt::Both(Prefer::T),
            Alt::TOnly,
            Alt::ColourOnly,
            Alt::Both(Prefer::Colour),
        ]
    };
    let mut spec = ParseSpec {
        min_code_size: variant.min_code_size,
        t_symbol: variant.t.unwrap_or(0),
        alt: Alt::ColourOnly,
        clear: ClearPolicy::Eager,
    };
    let mut best: Option<(u64, Alt, u8, Vec<u16>, bool)> = None;
    for &alt in modes {
        spec.alt = alt;
        spec.min_code_size = if alt == Alt::TOnly {
            variant.forced_min_code_size
        } else {
            variant.min_code_size
        };
        let Scratch { trie, cells, .. } = scratch;
        let parsed = lzw::parse(cells, &spec, trie)?;
        if best.as_ref().is_none_or(|(bits, ..)| parsed.bits < *bits) {
            best = Some((
                parsed.bits,
                alt,
                spec.min_code_size,
                parsed.codes,
                parsed.filled,
            ));
        }
    }
    let (mut bits, alt, min_code_size, mut codes, filled) = best?;
    spec.min_code_size = min_code_size;
    if filled {
        spec.alt = alt;
        let policies: &[ClearPolicy] = match compat {
            Compat::Default => &[
                ClearPolicy::Forward,
                ClearPolicy::Retroactive,
                ClearPolicy::Never,
            ],
            Compat::Conservative => &[ClearPolicy::Forward, ClearPolicy::Retroactive],
        };
        for &clear in policies {
            spec.clear = clear;
            let Scratch { trie, cells, .. } = scratch;
            if let Some(parsed) = lzw::parse(cells, &spec, trie) {
                if parsed.bits < bits {
                    bits = parsed.bits;
                    codes = parsed.codes;
                }
            }
        }
        if alt == Alt::ColourOnly {
            spec.clear = if compat == Compat::Default {
                ClearPolicy::Never
            } else {
                ClearPolicy::Retroactive
            };
            let Scratch { trie, cells, .. } = scratch;
            if let Some(lazy) = lzw::parse_lazy(cells, &spec, trie) {
                if lazy.bits < bits {
                    bits = lazy.bits;
                    codes = lazy.codes;
                }
            }
        }
    }
    Some(Best {
        wire: wire_len(bits, variant.local.as_ref().map_or(0, Vec::len)),
        codes,
        min_code_size,
        t: variant.t,
        local: variant.local.clone(),
    })
}

pub(super) fn encode_frame(
    req: &FrameRequest<'_>,
    scratch: &mut Scratch,
) -> Result<Encoded, Infeasible> {
    let Some(region) = survey(req) else {
        return Err(Infeasible { colours: 0 });
    };
    let t_required = req.force_t || region.must_t;
    let t_useful = region.t_ok_any;
    let mut with_t_options = Vec::with_capacity(2);
    if t_required || t_useful {
        with_t_options.push(true);
    }
    if !t_required {
        with_t_options.push(false);
    }

    let mut best: Option<(Best, bool, Option<ParseShape>)> = None;
    let consider = |candidate: Option<Best>,
                    global: bool,
                    shape: Option<ParseShape>,
                    best: &mut Option<(Best, bool, Option<ParseShape>)>| {
        if let Some(candidate) = candidate {
            if best.as_ref().is_none_or(|(b, ..)| candidate.wire < b.wire) {
                *best = Some((candidate, global, shape));
            }
        }
    };

    for local in [false, true] {
        if !local && req.global.is_none() {
            continue;
        }
        for &with_t in &with_t_options {
            let mut variants = Vec::with_capacity(2);
            if local {
                variants.push(local_variant(&region, with_t, false));
                variants.push(local_variant(&region, with_t, true));
            } else {
                let global = req.global.expect("checked above");
                variants.push(global_variant(&region, global, with_t, TIndex::Free));
                if with_t {
                    variants.push(global_variant(&region, global, with_t, TIndex::Lowest));
                }
            }
            let mut previous_t = None;
            for variant in variants.into_iter().flatten() {
                // The ways of picking T and of filling a table often agree.
                let signature = (variant.t, variant.local.as_ref().map(Vec::len));
                if previous_t.as_ref() == Some(&signature) {
                    continue;
                }
                previous_t = Some(signature);
                let shape = ParseShape::of(&variant);
                if let Some((chosen, _, Some(original))) = &best {
                    if Some(*original) == shape {
                        let old_table = chosen
                            .local
                            .as_ref()
                            .map_or(0, |table| table_bytes(table.len()));
                        let wire = chosen.wire - old_table + own_table_bytes(&variant);
                        #[cfg(test)]
                        if scratch.check_equivalent {
                            let both =
                                fill_cells(req, &region, &variant, &mut scratch.cells).unwrap();
                            let fresh = best_parse(req.compat, &variant, both, scratch).unwrap();
                            assert_eq!(fresh.wire, wire);
                            scratch.equivalent_skips += 1;
                        }
                        // Equal code lengths plus a table at least as large cannot improve the
                        // winner. In particular, a local relabeling of a usable global table
                        // does not need another four symbol-mode walks and clear-policy walks.
                        let skip = wire >= chosen.wire;
                        #[cfg(test)]
                        let skip = skip && !scratch.force_fresh;
                        if skip {
                            continue;
                        }
                    }
                }
                let both = {
                    let Scratch { cells, .. } = scratch;
                    fill_cells(req, &region, &variant, cells)
                };
                let Some(both) = both else { continue };
                let candidate = best_parse(req.compat, &variant, both, scratch);
                consider(candidate, !local, shape, &mut best);
            }
        }
    }

    match best {
        Some((best, uses_global, _)) => Ok(Encoded {
            wire: best.wire,
            frame: OutFrame {
                rect: req.rect,
                delay: req.delay,
                disposal: req.disposal,
                transparent: best.t,
                local: best.local,
                min_code_size: best.min_code_size,
                data: lzw::pack(&best.codes, best.min_code_size),
            },
            uses_global,
        }),
        None => Err(Infeasible {
            colours: region.stats.iter().filter(|s| s.must > 0).count() as u32
                + u32::from(t_required),
        }),
    }
}

/// What `encode_frame` would take, roughly and fast: one table, one transparent index, one
/// parse with the wildcard symbol mode and no search over clear policies. The planner ranks
/// endings with it and encodes only the contenders for real. None when that one variant cannot
/// store the frame.
pub(super) fn estimate_frame(req: &FrameRequest<'_>, scratch: &mut Scratch) -> Option<usize> {
    let indexed = req.rect.area() >= 4096;
    #[cfg(test)]
    let indexed = indexed && !scratch.force_fresh;
    if let Some(global) = req.global.filter(|_| indexed) {
        if let Ok(price) = estimate_indexed(req, global, scratch) {
            return price;
        }
    }
    let region = survey(req)?;
    let with_t = req.force_t || region.must_t || region.t_ok_any;
    let variant = req
        .global
        .and_then(|global| global_variant(&region, global, with_t, TIndex::Free))
        .or_else(|| local_variant(&region, with_t, false))
        .or_else(|| local_variant(&region, with_t, true))?;
    let both = {
        let Scratch { cells, .. } = scratch;
        fill_cells(req, &region, &variant, cells)?
    };
    let alt = if variant.t.is_some() && both > 0 {
        Alt::Both(Prefer::T)
    } else {
        Alt::ColourOnly
    };
    let spec = ParseSpec {
        min_code_size: variant.min_code_size,
        t_symbol: variant.t.unwrap_or(0),
        alt,
        clear: ClearPolicy::Eager,
    };
    let Scratch { trie, cells, .. } = scratch;
    let parsed = lzw::parse(cells, &spec, trie)?;
    Some(wire_len(
        parsed.bits,
        variant.local.as_ref().map_or(0, Vec::len),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::table::Usage;
    use super::*;

    #[test]
    fn a_local_table_wins_exactly_when_its_codes_are_narrower() {
        let drawn = [
            Px::opaque(10, 200, 30),
            Px::opaque(200, 10, 90),
            Px::opaque(40, 40, 220),
            Px::opaque(230, 220, 20),
        ];
        let width = 256usize;
        let mut state = 0x2545_f491u32;
        let target: Vec<Px> = (0..width * width)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                drawn[(state >> 24) as usize % 4]
            })
            .collect();
        let screen = vec![Px::TRANSPARENT; width * width];
        fn request<'a>(
            target: &'a [Px],
            screen: &'a [Px],
            width: usize,
            global: &'a GlobalTable,
        ) -> FrameRequest<'a> {
            FrameRequest {
                target,
                screen,
                width,
                rect: Rect::full(width as u16, width as u16),
                disposal: Disposal::Keep,
                delay: PlayedDelay::from_centiseconds(5),
                force_t: false,
                global: Some(global),
                compat: Compat::Default,
            }
        }

        // The four colours sit at the top of a 256-entry table: the global
        // stream starts at nine bits, a table of the frame's own at three.
        let mut usage = WordMap::default();
        for id in 0..252u32 {
            usage.insert(
                Px::opaque(id as u8, (252 - id) as u8, 7).bits(),
                Usage {
                    frames: 1,
                    pixels: 1_000,
                },
            );
        }
        for colour in drawn {
            usage.insert(
                colour.bits(),
                Usage {
                    frames: 1,
                    pixels: 1,
                },
            );
        }
        let wide = GlobalTable::new(&usage).unwrap();
        assert_eq!(wide.colours.len(), 256);
        let cells: Vec<_> = target
            .iter()
            .map(|px| HAS_COLOUR | u16::from(wide.index[&px.bits()]))
            .collect();
        let parsed = lzw::parse(
            &cells,
            &ParseSpec {
                min_code_size: 8,
                t_symbol: 0,
                alt: Alt::ColourOnly,
                clear: ClearPolicy::Eager,
            },
            &mut lzw::Trie::new(),
        )
        .unwrap();
        assert!(
            wire_len(parsed.bits, 0) >= 8192,
            "exercise the removed byte cutoff, not a small-frame probe"
        );
        let encoded = encode_frame(
            &request(&target, &screen, width, &wide),
            &mut Scratch::new(),
        )
        .unwrap();
        assert!(!encoded.uses_global);
        assert!(encoded.frame.local.is_some());
        assert_eq!(encoded.frame.min_code_size, 2);

        // The same colours at the bottom of the table start the global stream
        // just as narrow: no local table can repay its own bytes.
        let mut usage = WordMap::default();
        for colour in drawn {
            usage.insert(
                colour.bits(),
                Usage {
                    frames: 1,
                    pixels: 1,
                },
            );
        }
        let narrow = GlobalTable::new(&usage).unwrap();
        let encoded = encode_frame(
            &request(&target, &screen, width, &narrow),
            &mut Scratch::new(),
        )
        .unwrap();
        assert!(encoded.uses_global);
        assert!(encoded.frame.local.is_none());
    }

    #[test]
    fn indexed_estimates_keep_cells_and_parse_prices() {
        for colours in [1usize, 7, 31, 255, 256] {
            let mut usage = WordMap::default();
            for id in 0..colours {
                usage.insert(
                    Px::opaque(id as u8, (id * 3) as u8, 7).bits(),
                    Usage {
                        frames: 1,
                        pixels: (colours - id) as u64,
                    },
                );
            }
            let global = GlobalTable::new(&usage).unwrap();
            let width = 72;
            let target: Vec<_> = (0..width * width)
                .map(|at| {
                    let id = (at * 47 + at / width) % colours;
                    if at % 19 == 0 {
                        Px::TRANSPARENT
                    } else {
                        Px::opaque(id as u8, (id * 3) as u8, 7)
                    }
                })
                .collect();
            let screen: Vec<_> = target
                .iter()
                .enumerate()
                .map(|(at, &px)| if at % 5 == 0 { px } else { Px::TRANSPARENT })
                .collect();
            for compat in [Compat::Default, Compat::Conservative] {
                for force_t in [false, true] {
                    let req = FrameRequest {
                        target: &target,
                        screen: &screen,
                        width,
                        rect: Rect {
                            x: 3,
                            y: 2,
                            w: 64,
                            h: 64,
                        },
                        disposal: Disposal::Keep,
                        delay: PlayedDelay::from_centiseconds(5),
                        force_t,
                        global: Some(&global),
                        compat,
                    };
                    let mut optimized = Scratch::new();
                    let mut fresh = Scratch::new();
                    fresh.force_fresh = true;
                    let price = estimate_frame(&req, &mut optimized);
                    assert_eq!(price, estimate_frame(&req, &mut fresh));
                    if price.is_some() {
                        assert_eq!(optimized.cells, fresh.cells);
                    }
                }
            }
        }
    }

    #[test]
    fn indexed_estimates_fall_back_for_missing_colours_and_illegal_erasure() {
        let width = 64;
        let colour = Px::opaque(10, 20, 30);
        let mut usage = WordMap::default();
        usage.insert(
            colour.bits(),
            Usage {
                frames: 1,
                pixels: 1,
            },
        );
        let global = GlobalTable::new(&usage).unwrap();
        for erasure in [false, true] {
            let mut target = vec![colour; width * width];
            let mut screen = vec![Px::TRANSPARENT; width * width];
            target[width * width - 1] = if erasure {
                Px::TRANSPARENT
            } else {
                Px::opaque(99, 88, 77)
            };
            if erasure {
                screen[width * width - 1] = colour;
            }
            let req = FrameRequest {
                target: &target,
                screen: &screen,
                width,
                rect: Rect {
                    x: 0,
                    y: 0,
                    w: width as u16,
                    h: width as u16,
                },
                disposal: Disposal::Keep,
                delay: PlayedDelay::from_centiseconds(5),
                force_t: false,
                global: Some(&global),
                compat: Compat::Default,
            };
            let indexed = estimate_indexed(&req, &global, &mut Scratch::new());
            if erasure {
                assert_eq!(indexed, Ok(None));
            } else {
                assert!(indexed.is_err());
            }
            let mut fresh = Scratch::new();
            fresh.force_fresh = true;
            assert_eq!(
                estimate_frame(&req, &mut Scratch::new()),
                estimate_frame(&req, &mut fresh)
            );
        }
    }

    #[test]
    fn indexed_estimates_preserve_unused_slots_and_full_palette_fallbacks() {
        let width = 64;
        let mut usage = WordMap::default();
        for id in 0..256u16 {
            usage.insert(
                Px::opaque(id as u8, 0, 0).bits(),
                Usage {
                    frames: 1,
                    pixels: u64::from(256 - id),
                },
            );
        }
        let global = GlobalTable::new(&usage).unwrap();
        for case in 0..4 {
            let target: Vec<_> = (0..width * width)
                .map(|at| match case {
                    0 => Px::opaque(250, 0, 0),
                    1 => Px::TRANSPARENT,
                    _ => Px::opaque((at % 256) as u8, 0, 0),
                })
                .collect();
            let screen: Vec<_> = target
                .iter()
                .copied()
                .map(|px| {
                    if case == 3 && px == Px::opaque(255, 0, 0) {
                        px
                    } else {
                        Px::TRANSPARENT
                    }
                })
                .collect();
            let req = FrameRequest {
                target: &target,
                screen: &screen,
                width,
                rect: Rect {
                    x: 0,
                    y: 0,
                    w: width as u16,
                    h: width as u16,
                },
                disposal: Disposal::Keep,
                delay: PlayedDelay::from_centiseconds(5),
                force_t: case == 0,
                global: Some(&global),
                compat: Compat::Default,
            };
            let mut optimized = Scratch::new();
            let mut fresh = Scratch::new();
            fresh.force_fresh = true;
            let price = estimate_frame(&req, &mut optimized);
            assert!(price.is_some(), "case {case}");
            assert_eq!(price, estimate_frame(&req, &mut fresh));
            assert_eq!(optimized.cells, fresh.cells);
        }
    }

    #[test]
    fn a_wide_composed_colour_book_keeps_the_full_parse_path() {
        let width = 64;
        let mut usage = WordMap::default();
        for id in 0..7u16 {
            let px = Px::opaque(id as u8, 0, 0);
            usage.insert(
                px.bits(),
                Usage {
                    frames: 1,
                    pixels: 1,
                },
            );
        }
        let global = GlobalTable::new(&usage).unwrap();
        let target: Vec<_> = (0..width * width)
            .map(|at| {
                let id = (at % 300) as u16;
                Px::opaque(id as u8, (id >> 8) as u8, 0)
            })
            .collect();
        let screen: Vec<_> = target
            .iter()
            .enumerate()
            .map(|(at, &px)| if at % 300 < 7 { Px::TRANSPARENT } else { px })
            .collect();
        let req = FrameRequest {
            target: &target,
            screen: &screen,
            width,
            rect: Rect {
                x: 0,
                y: 0,
                w: width as u16,
                h: width as u16,
            },
            disposal: Disposal::Keep,
            delay: PlayedDelay::from_centiseconds(5),
            force_t: false,
            global: Some(&global),
            compat: Compat::Default,
        };
        let mut scratch = Scratch::new();
        scratch.check_equivalent = true;
        let encoded = encode_frame(&req, &mut scratch).unwrap();
        let mut fresh = Scratch::new();
        fresh.force_fresh = true;
        let control = encode_frame(&req, &mut fresh).unwrap();
        assert_eq!(scratch.equivalent_skips, 0);
        assert_eq!(encoded.wire, control.wire);
        assert_eq!(encoded.frame.local, control.frame.local);
        assert_eq!(encoded.frame.data, control.frame.data);
    }

    #[test]
    fn relabeled_tables_match_fresh_full_parses_in_both_compat_modes() {
        let mut checked = 0;
        for compat in [Compat::Default, Compat::Conservative] {
            for colours in [7usize, 8, 15, 16, 31, 32, 63] {
                for alpha in [false, true] {
                    let width = if colours == 7 { 128 } else { 64 };
                    let mut rng = 19u64;
                    let target: Vec<_> = (0..width * width)
                        .map(|at| {
                            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                            let level = (rng >> 32) as usize % colours;
                            if alpha && at % 17 == 0 {
                                Px::TRANSPARENT
                            } else {
                                Px::opaque((level * 3) as u8, (level * 3) as u8, (level * 3) as u8)
                            }
                        })
                        .collect();
                    let screen: Vec<_> = target
                        .iter()
                        .enumerate()
                        .map(|(at, &px)| {
                            if at % 7 == 0 || px.is_transparent() {
                                px
                            } else {
                                Px::TRANSPARENT
                            }
                        })
                        .collect();
                    let mut usage = WordMap::default();
                    for level in 0..colours {
                        let px =
                            Px::opaque((level * 3) as u8, (level * 3) as u8, (level * 3) as u8);
                        usage.insert(
                            px.bits(),
                            Usage {
                                frames: 1,
                                pixels: (level + 1) as u64,
                            },
                        );
                    }
                    let global = GlobalTable::new(&usage).unwrap();
                    let req = FrameRequest {
                        target: &target,
                        screen: &screen,
                        width,
                        rect: Rect {
                            x: 0,
                            y: 0,
                            w: width as u16,
                            h: width as u16,
                        },
                        disposal: Disposal::Keep,
                        delay: PlayedDelay::from_centiseconds(5),
                        force_t: false,
                        global: Some(&global),
                        compat,
                    };
                    let mut scratch = Scratch::new();
                    scratch.check_equivalent = true;
                    let encoded = encode_frame(&req, &mut scratch).unwrap();
                    let mut fresh = Scratch::new();
                    fresh.force_fresh = true;
                    let control = encode_frame(&req, &mut fresh).unwrap();
                    assert_eq!(encoded.wire, control.wire);
                    assert_eq!(encoded.uses_global, control.uses_global);
                    assert_eq!(encoded.frame.transparent, control.frame.transparent);
                    assert_eq!(encoded.frame.min_code_size, control.frame.min_code_size);
                    assert_eq!(encoded.frame.local, control.frame.local);
                    assert_eq!(encoded.frame.data, control.frame.data);
                    assert!(!encoded.frame.data.is_empty());
                    checked += scratch.equivalent_skips;
                }
            }
        }
        assert!(checked >= 12, "only {checked} equivalent variants checked");
    }
}
