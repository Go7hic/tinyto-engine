//! The Exact parse: LZW of an index plane in which a pixel may be drawn as one of two symbols.
//!
//! A pixel of a frame is either transparent in the source (it can only be the transparent
//! symbol T, and the screen is transparent there), or it has a colour. A coloured pixel is drawn
//! as its colour's index, and also as T when the screen already shows exactly that colour. No
//! other symbol is legal, so every parse is a zero-distortion parse: the screen after the frame
//! is the source whichever legal symbols the parse picks, and the choice is free to be the one
//! that makes the code stream short. T is a wildcard that a dictionary match can use wherever
//! it extends the match while preserving the displayed pixels.
//!
//! The parse is greedy longest match. At each step it keeps the set of dictionary nodes that
//! the pixels so far spell with some legal choice of symbols (usually one node; at most `BEAM`),
//! extends it pixel by pixel, and takes the first node of the last non-empty set. The set is
//! ordered by the symbol preference, so ties go the way [`Prefer`] says.
//!
//! The dictionary is defined the way a decoder defines it. After a code `c` the decoder adds
//! `string(c) + first symbol of the next code's string`; the encoder does not know that symbol
//! until it has chosen the next match, because with a wildcard the first symbol of the next match
//! is a choice. It adds the entry for the one symbol the entry could be used with before the
//! next match is parsed (a tentative entry: the next code may be that very entry, the "KwKwK"
//! case, which only exists when the first symbol of the next string equals the first symbol of
//! `string(c)`), and takes it back if the next match starts with another symbol.

use super::{code_width, trie::Trie};

/// Cell bit: the pixel has a colour with an index in the table; the index is the low byte.
pub(crate) const HAS_COLOUR: u16 = 1 << 8;
/// Cell bit: T is legal here (the screen shows the pixel already, or the pixel is transparent).
pub(crate) const T_OK: u16 = 1 << 9;

/// Which symbol the parse tries first when a pixel can be drawn as either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prefer {
    Colour,
    T,
}

/// Which of a pixel's legal symbols the parse may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Alt {
    /// Either, exploring both.
    Both(Prefer),
    /// The colour, T only where the pixel has none.
    ColourOnly,
    /// T wherever it is legal.
    TOnly,
}

/// When the stream sends a clear code and starts its dictionary again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClearPolicy {
    /// Never: once the dictionary is full it stays as it is for the rest of the frame.
    Never,
    /// As soon as the dictionary is full.
    Eager,
    /// After the dictionary is full, when the bits per pixel of the recent codes rise clearly
    /// above what they were when it filled.
    Forward,
    /// As `Forward`, but the clear code goes back to where the recent codes were cheapest and
    /// everything after it is parsed again. The dictionary has not changed since it filled, so
    /// going back costs no state.
    Retroactive,
}

pub(crate) struct ParseSpec {
    pub min_code_size: u8,
    /// The transparent index; only read where a cell allows T.
    pub t_symbol: u8,
    pub alt: Alt,
    pub clear: ClearPolicy,
}

pub(crate) struct Parsed {
    /// Every code of the stream including the clear codes and the end code.
    pub codes: Vec<u16>,
    pub bits: u64,
    /// Whether the dictionary filled up at some point.
    pub filled: bool,
}

/// Most dictionary nodes followed at once. A frontier this wide means both T and colour are
/// legal over a long stretch; past it the later nodes are dropped (the parse is still correct,
/// only less greedy).
const BEAM: usize = 32;

#[inline(always)]
fn symbols<const MODE: u8>(cell: u16, t: u8) -> ([u8; 2], usize) {
    let colour = cell & HAS_COLOUR != 0;
    let t_ok = cell & T_OK != 0;
    let c = cell as u8;
    match MODE {
        0 => match (colour, t_ok) {
            (true, true) => ([c, t], 2),
            (true, false) => ([c, 0], 1),
            (false, true) => ([t, 0], 1),
            (false, false) => ([0, 0], 0),
        },
        1 => match (colour, t_ok) {
            (true, true) => ([t, c], 2),
            (true, false) => ([c, 0], 1),
            (false, true) => ([t, 0], 1),
            (false, false) => ([0, 0], 0),
        },
        2 => {
            if colour {
                ([c, 0], 1)
            } else if t_ok {
                ([t, 0], 1)
            } else {
                ([0, 0], 0)
            }
        }
        3 => {
            if t_ok {
                ([t, 0], 1)
            } else if colour {
                ([c, 0], 1)
            } else {
                ([0, 0], 0)
            }
        }
        _ => unreachable!("symbol mode is selected by parse"),
    }
}

/// Where a retroactive clear can go back to.
#[derive(Clone, Copy)]
struct Checkpoint {
    pos: usize,
    codes: usize,
    bits: u64,
    emitted: u32,
}

/// The forward clear trigger: an exponentially weighted average of bits per pixel of the recent
/// codes, in 16.16 fixed point so the decision does not depend on float rounding.
struct Watch {
    average: i64,
    seen: bool,
    reference: Option<i64>,
    since_full: u32,
    best: Option<(i64, Checkpoint)>,
}

/// Codes that must follow the dictionary filling before a clear can be triggered.
const MIN_CODES_AFTER_FULL: u32 = 16;

impl Watch {
    fn new() -> Self {
        Watch {
            average: 0,
            seen: false,
            reference: None,
            since_full: 0,
            best: None,
        }
    }

    fn observe(&mut self, width: u8, pixels: usize) {
        let sample = (i64::from(width) << 16) / pixels as i64;
        if self.seen {
            self.average += (sample - self.average) >> 4;
        } else {
            self.average = sample;
            self.seen = true;
        }
    }

    /// Called at each code boundary once the dictionary is full; true when the recent codes are
    /// clearly worse than when it filled.
    fn full_boundary(&mut self, here: Checkpoint) -> bool {
        let reference = *self.reference.get_or_insert(self.average);
        self.since_full += 1;
        if self.best.is_none_or(|(best, _)| self.average < best) {
            self.best = Some((self.average, here));
        }
        self.since_full >= MIN_CODES_AFTER_FULL && self.average * 4 > reference * 5
    }
}

/// Parses `cells` (one per pixel, row order) into an LZW code stream, or None when some pixel
/// has no legal symbol under `spec.alt`.
pub(crate) fn parse(cells: &[u16], spec: &ParseSpec, trie: &mut Trie) -> Option<Parsed> {
    match spec.alt {
        Alt::Both(Prefer::Colour) => parse_mode::<0, true>(cells, spec, trie),
        Alt::Both(Prefer::T) => parse_mode::<1, true>(cells, spec, trie),
        Alt::ColourOnly => parse_mode::<2, true>(cells, spec, trie),
        Alt::TOnly => parse_mode::<3, true>(cells, spec, trie),
    }
}

fn parse_mode<const MODE: u8, const SWAP_REFERENCES: bool>(
    cells: &[u16],
    spec: &ParseSpec,
    trie: &mut Trie,
) -> Option<Parsed> {
    // The alphabet is fixed for the whole frame, including its dictionary clears.
    // Select storage here so wide-alphabet lookups keep the original hash kernel.
    if (1..=7).contains(&spec.min_code_size) {
        parse_storage::<MODE, SWAP_REFERENCES, true, false>(cells, spec, trie)
    } else {
        parse_storage::<MODE, SWAP_REFERENCES, false, false>(cells, spec, trie)
    }
}

/// A separate fixed-plane candidate. Once the dictionary is full, its paths
/// no longer change: compare two-code coverage before shortening a match.
/// Prefixes are limited to 32 pixels and second matches to 256; this is a
/// bounded heuristic, not an optimal parse. The caller keeps its greedy result.
pub(crate) fn parse_lazy(cells: &[u16], spec: &ParseSpec, trie: &mut Trie) -> Option<Parsed> {
    debug_assert_eq!(spec.alt, Alt::ColourOnly);
    if (1..=7).contains(&spec.min_code_size) {
        parse_storage::<2, true, true, true>(cells, spec, trie)
    } else {
        parse_storage::<2, true, false, true>(cells, spec, trie)
    }
}

fn fixed_match<const DIRECT: bool>(cells: &[u16], t: u8, trie: &Trie) -> Option<(u16, usize)> {
    let (legal, count) = symbols::<2>(*cells.first()?, t);
    if count == 0 {
        return None;
    }
    let mut code = u16::from(legal[0]);
    let mut len = 1;
    for &cell in cells.iter().skip(1).take(255) {
        let (legal, count) = symbols::<2>(cell, t);
        if count == 0 {
            return None;
        }
        let Some(next) = trie.child::<DIRECT>(code, legal[0]) else {
            break;
        };
        code = next;
        len += 1;
    }
    Some((code, len))
}

fn parse_storage<
    const MODE: u8,
    const SWAP_REFERENCES: bool,
    const DIRECT: bool,
    const LAZY: bool,
>(
    cells: &[u16],
    spec: &ParseSpec,
    trie: &mut Trie,
) -> Option<Parsed> {
    let m = spec.min_code_size;
    let clear = 1u16 << m;
    let end = clear + 1;
    let n = cells.len();
    trie.reset(clear);

    let mut codes = Vec::with_capacity(n / 4 + 16);
    codes.push(clear);
    let mut bits = u64::from(code_width(m, 0));
    // Data codes since the last clear code.
    let mut emitted = 0u32;
    let mut pos = 0usize;
    // The code whose entry is waiting for the first symbol of the next match.
    let mut pending: Option<u16> = None;
    let mut filled = false;
    let mut watch = Watch::new();
    let mut current_storage = [0u16; BEAM];
    let mut next_storage = [0u16; BEAM];
    let mut frontier = &mut current_storage;
    let mut next_frontier = &mut next_storage;

    while pos < n {
        if trie.is_full() {
            filled = true;
            pending = None;
            let send_clear = match spec.clear {
                ClearPolicy::Never => false,
                ClearPolicy::Eager => true,
                ClearPolicy::Forward | ClearPolicy::Retroactive => {
                    let here = Checkpoint {
                        pos,
                        codes: codes.len(),
                        bits,
                        emitted,
                    };
                    let trigger = watch.full_boundary(here);
                    if trigger && spec.clear == ClearPolicy::Retroactive {
                        if let Some((_, back)) = watch.best {
                            codes.truncate(back.codes);
                            bits = back.bits;
                            emitted = back.emitted;
                            pos = back.pos;
                        }
                    }
                    trigger
                }
            };
            if send_clear {
                codes.push(clear);
                bits += u64::from(code_width(m, emitted));
                emitted = 0;
                trie.reset(clear);
                watch = Watch::new();
            }
        }

        let (first, count) = symbols::<MODE>(cells[pos], spec.t_symbol);
        if count == 0 {
            return None;
        }
        // The entry the previous code leaves open, tentatively with the one symbol it could be
        // used with: a KwKwK code is the previous string followed by its own first symbol.
        let mut tentative = None;
        if let Some(parent) = pending {
            let symbol = trie.first_of(parent);
            if first[..count].contains(&symbol) {
                trie.insert::<DIRECT>(parent, symbol);
                tentative = Some(symbol);
            }
        }

        let mut width = 0usize;
        for &symbol in &first[..count] {
            frontier[width] = u16::from(symbol);
            width += 1;
        }
        let mut depth = 1usize;
        while pos + depth < n {
            let (legal, count) = symbols::<MODE>(cells[pos + depth], spec.t_symbol);
            let mut found = 0usize;
            'extend: for &node in &frontier[..width] {
                for &symbol in &legal[..count] {
                    if let Some(child) = trie.child::<DIRECT>(node, symbol) {
                        next_frontier[found] = child;
                        found += 1;
                        if found == BEAM {
                            break 'extend;
                        }
                    }
                }
            }
            if found == 0 {
                if count == 0 {
                    return None;
                }
                break;
            }
            if SWAP_REFERENCES {
                // Only the populated prefix is live. Exchange the read/write
                // buffers rather than moving all BEAM entries at every depth.
                std::mem::swap(&mut frontier, &mut next_frontier);
            } else {
                // Retain the original payload exchange for the test oracle.
                std::mem::swap(frontier, next_frontier);
            }
            width = found;
            depth += 1;
        }
        let mut chosen = frontier[0];
        if LAZY && trie.is_full() && (2..=32).contains(&depth) && pos + depth < n {
            let (_, next) = fixed_match::<DIRECT>(&cells[pos + depth..], spec.t_symbol, trie)?;
            let mut coverage = depth + next;
            let mut prefix = u16::from(first[0]);
            let mut chosen_depth = depth;
            for length in 1..depth {
                let (_, next) = fixed_match::<DIRECT>(&cells[pos + length..], spec.t_symbol, trie)?;
                if length + next > coverage {
                    coverage = length + next;
                    chosen = prefix;
                    chosen_depth = length;
                }
                let (legal, _) = symbols::<2>(cells[pos + length], spec.t_symbol);
                prefix = trie.child::<DIRECT>(prefix, legal[0])?;
            }
            depth = chosen_depth;
        }

        if let Some(parent) = pending {
            let symbol = trie.first_of(chosen);
            if tentative != Some(symbol) {
                if tentative.is_some() {
                    trie.pop_last::<DIRECT>();
                }
                trie.insert::<DIRECT>(parent, symbol);
            }
        }

        let code_bits = code_width(m, emitted);
        codes.push(chosen);
        bits += u64::from(code_bits);
        emitted += 1;
        watch.observe(code_bits, depth);
        pos += depth;
        pending = (pos < n).then_some(chosen);
    }
    codes.push(end);
    bits += u64::from(code_width(m, emitted));
    Some(Parsed {
        codes,
        bits,
        filled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturated_lazy_candidates_preserve_indices_clears_and_code_widths() {
        let mut state = 0x71a2_83b4_95c6_d7e8u64;
        let mut changed = false;
        for m in [2, 4, 8] {
            let mask = (1u16 << m) - 1;
            let t = mask as u8;
            let indices: Vec<u8> = (0..60_000)
                .map(|p| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let value = state as u16;
                    (value & if p % 1000 < 700 { mask.min(7) } else { mask }) as u8
                })
                .collect();
            let cells: Vec<u16> = indices
                .iter()
                .enumerate()
                .map(|(p, &index)| {
                    if index == t && p % 2 == 0 {
                        T_OK
                    } else {
                        HAS_COLOUR | T_OK | u16::from(index)
                    }
                })
                .collect();
            for clear in [
                ClearPolicy::Never,
                ClearPolicy::Eager,
                ClearPolicy::Forward,
                ClearPolicy::Retroactive,
            ] {
                let spec = ParseSpec {
                    min_code_size: m,
                    t_symbol: t,
                    alt: Alt::ColourOnly,
                    clear,
                };
                let mut trie = Trie::new();
                let greedy = parse(&cells, &spec, &mut trie).unwrap();
                let lazy = parse_lazy(&cells, &spec, &mut trie).unwrap();
                assert!(lazy.filled);
                changed |= lazy.codes != greedy.codes;
                assert_eq!(
                    super::super::pack(&lazy.codes, m).len() as u64,
                    lazy.bits.div_ceil(8)
                );
                assert_eq!(
                    crate::testutil::decode_indices(&lazy.codes, m, 200, 300).unwrap(),
                    indices
                );
                let fixed = super::super::FixedReparse::new().pack(&indices, t, m, clear);
                assert!(fixed.len() <= super::super::pack(&greedy.codes, m).len());
            }
            for bad in [0, cells.len() / 2, cells.len() - 1] {
                let mut invalid = cells.clone();
                invalid[bad] = 0;
                let spec = ParseSpec {
                    min_code_size: m,
                    t_symbol: t,
                    alt: Alt::ColourOnly,
                    clear: ClearPolicy::Never,
                };
                assert!(parse_lazy(&invalid, &spec, &mut Trie::new()).is_none());
            }
        }
        assert!(
            changed,
            "fixtures must exercise lazy choices after saturation"
        );
    }

    #[test]
    fn frontier_references_preserve_codes_bits_clears_and_invalid_cells() {
        let mut before = Trie::new();
        let mut after = Trie::new();
        let mut seed = 0x71A2_83B4_95C6_D7E8u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u16
        };
        let mut filled = false;
        let mut retroactive = false;
        for m in [2, 3, 4, 5, 6, 7, 8, 2] {
            let mask = (1u16 << m) - 1;
            let cases = [
                Vec::new(),
                vec![HAS_COLOUR | T_OK | mask],
                // Equal alternatives duplicate paths until the frontier hits BEAM.
                vec![HAS_COLOUR | T_OK | mask; 1024],
                (0..257).map(|p| HAS_COLOUR | T_OK | (p % 3)).collect(),
                (0..60_000)
                    .map(|p| {
                        let value = random();
                        let symbol = value & if p < 30_000 { 3 } else { mask };
                        match value >> 8 & 3 {
                            0 => T_OK,
                            1 => HAS_COLOUR | T_OK | symbol,
                            _ => HAS_COLOUR | symbol,
                        }
                    })
                    .collect(),
                vec![HAS_COLOUR, 0, T_OK],
                vec![0, HAS_COLOUR, T_OK],
                vec![HAS_COLOUR, T_OK, 0],
            ];
            for cells in cases {
                for clear in [
                    ClearPolicy::Eager,
                    ClearPolicy::Never,
                    ClearPolicy::Forward,
                    ClearPolicy::Retroactive,
                ] {
                    for mode in 0..4 {
                        let alt = [
                            Alt::Both(Prefer::Colour),
                            Alt::Both(Prefer::T),
                            Alt::ColourOnly,
                            Alt::TOnly,
                        ][mode];
                        let spec = ParseSpec {
                            min_code_size: m,
                            t_symbol: mask as u8,
                            alt,
                            clear,
                        };
                        let reference = match mode {
                            0 => parse_mode::<0, false>(&cells, &spec, &mut before),
                            1 => parse_mode::<1, false>(&cells, &spec, &mut before),
                            2 => parse_mode::<2, false>(&cells, &spec, &mut before),
                            _ => parse_mode::<3, false>(&cells, &spec, &mut before),
                        };
                        let actual = parse(&cells, &spec, &mut after);
                        match (reference, actual) {
                            (Some(reference), Some(actual)) => {
                                filled |= reference.filled;
                                retroactive |= clear == ClearPolicy::Retroactive
                                    && reference.codes.iter().filter(|&&c| c == 1u16 << m).count()
                                        > 1;
                                assert_eq!(
                                    reference.codes, actual.codes,
                                    "m={m} mode={mode} clear={clear:?}"
                                );
                                assert_eq!(reference.bits, actual.bits);
                                assert_eq!(reference.filled, actual.filled);
                            }
                            (None, None) => {}
                            _ => panic!("feasibility differs: m={m} mode={mode} clear={clear:?}"),
                        }
                    }
                }
            }
        }
        assert!(
            filled && retroactive,
            "must exercise full dictionaries and backward clears"
        );
    }
}
