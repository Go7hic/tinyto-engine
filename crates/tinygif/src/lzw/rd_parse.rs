//! The rate-distortion parse: LZW of one frame in which every pixel may be drawn as one of
//! several symbols, chosen to minimise `bits + λ · distortion` with the screen the decoder will
//! really have.
//!
//! Each pixel has a class. `MustT`: the source is transparent there, only T is legal. `NoT`: the
//! screen is transparent and the source is not (or showing the screen would break an error
//! ceiling), so T is illegal. `Free`: either T (the screen stays, at the distortion of showing
//! it) or one of the palette entries nearest the pixel's colour (at the distortion of that
//! entry, after error diffusion).
//!
//! The parse is a greedy walk over the codes. At each position a bounded depth-first search over
//! the dictionary (restricted to the shortlist of nearest entries per pixel, plus T) lists the
//! codes that could be emitted and what they cost; the code with the least cost per covered pixel
//! wins, after a one-step lookahead over the best few candidates with a quarter of the search
//! budget. Costs count the code width the decoder will use, exactly. The dictionary is built the
//! way a decoder builds it: after a code, the entry "previous string + first symbol of this
//! string" (so the code the decoder would number next is only usable as the KwKwK case).
//!
//! Dithering: inside a code the error of each pixel carries to the next pixel of the row
//! (one dimension, so a search branch carries three numbers); once a code is chosen the
//! Floyd–Steinberg shares for the next row are added to the shared error plane. The clear code is
//! sent by a forward trigger only (the bits per pixel of recent codes rising clearly above where
//! they were when the dictionary filled) or eagerly when the table is full.
//!
//! All arithmetic is `f32` addition, subtraction, multiplication, division and comparison, which
//! IEEE 754 makes the same on every platform; there is no transcendental function and no fused
//! multiply-add, so a fixed input gives a fixed code stream.

use super::{code_width, distance::Distances, TABLE_SIZE};
use crate::Stop;

pub(crate) type V3 = [f32; 3];
pub(crate) const DISTANCE_BYTES: u64 = super::distance::MAX_BYTES;

/// Pixel classes (see the module docs).
pub(crate) const FREE: u8 = 0;
pub(crate) const MUST_T: u8 = 1;
pub(crate) const NO_T: u8 = 2;

const NONE: u32 = u32::MAX;
/// Error carried by diffusion is clamped to this many units of the x100 Oklab scale per
/// channel.
const CLAMP: f32 = 15.0;

#[inline(always)]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn selected_carry(target: V3, selected: V3, gain: f32) -> V3 {
    sub(target, selected).map(|e| (e.clamp(-CLAMP, CLAMP) * gain) * (7.0 / 16.0))
}

#[inline(always)]
fn d2(e: V3) -> f32 {
    e[0] * e[0] + e[1] * e[1] + e[2] * e[2]
}

/// How hard the search works (see `Effort`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Search {
    /// Palette entries per pixel the search may start a code with.
    pub k: usize,
    /// Dictionary nodes one search may expand.
    pub budget: usize,
    /// Candidates that get a lookahead.
    pub topk: usize,
    /// Expansions of a lookahead search: a quarter of the main one.
    pub lookahead_budget: usize,
}

impl Search {
    pub(crate) fn new(k: usize, budget: usize, topk: usize) -> Search {
        Search {
            k,
            budget,
            topk,
            lookahead_budget: (budget / 4).max(k + 1),
        }
    }
}

pub(crate) struct Params {
    pub selected_error: bool,
    pub lambda: f32,
    /// Share of a pixel's error handed on by diffusion.
    pub gain: f32,
    pub min_code_size: u8,
    pub t: u8,
    /// Clear as soon as the dictionary is full (otherwise the forward trigger decides).
    pub eager_clear: bool,
    pub search: Search,
    /// A symbol costing at most this many bits of weighted distortion (`λ · d`) is free for the
    /// longest-match walk.
    pub free_bits: f32,
}

/// Per-colour tables, shared by every frame and probe.
pub(crate) struct Tables<'a> {
    /// Lab of each colour id on the x100 scale.
    pub lab: &'a [V3],
    /// `search.k` palette symbols per colour id, nearest first.
    pub shortlist: &'a [u8],
    /// Lab of each palette symbol.
    pub palette: &'a [V3],
}

/// One frame's rectangle, pixel by pixel in row order.
pub(crate) struct Field<'a> {
    pub width: usize,
    pub ids: &'a [u32],
    pub class: &'a [u8],
    /// Weight of an error at each pixel.
    pub weight: &'a [f32],
    /// Weighted distortion of showing the screen at each `Free` pixel.
    pub screen_error: &'a [f32],
}

/// The parse was stopped by the caller.
#[derive(Debug)]
pub(crate) struct Stopped;

// ---------------------------------------------------------------------------------------------
// The dictionary

const MAX_GENERATION: u32 = u32::MAX;
struct Dict {
    prefix: Vec<u16>,
    suffix: Vec<u8>,
    /// Whether the string contains only T. The previous first-symbol array was unused
    /// outside its own propagation; this makes the same storage useful at commit time.
    all_t: Vec<u8>,
    t: u8,
    // A row holds 16-bit codes. Its generation is in children; first insertion
    // clears that row, so stale edges never require per-cell generation bits.
    table: Vec<u16>,
    /// Generation of the last inserted outgoing edge for each code. A dead end can stop a
    /// search before testing every shortlisted symbol against the direct-lookup table.
    children: Vec<u32>,
    symbol_bits: usize,
    generation: u32,
    next: u32,
    clear: u32,
}

impl Dict {
    fn new() -> Dict {
        Dict {
            prefix: vec![0; usize::from(TABLE_SIZE)],
            suffix: vec![0; usize::from(TABLE_SIZE)],
            all_t: vec![0; usize::from(TABLE_SIZE)],
            t: 0,
            table: Vec::new(),
            children: vec![0; usize::from(TABLE_SIZE)],
            symbol_bits: 0,
            generation: 1,
            next: 0,
            clear: 0,
        }
    }

    /// The symbols of the string of `code`, in order, appended to `out` (which is cleared).
    fn string(&self, code: u32, out: &mut Vec<u8>) {
        out.clear();
        let mut code = code;
        while code >= self.clear + 2 {
            out.push(self.suffix[code as usize]);
            code = u32::from(self.prefix[code as usize]);
        }
        out.push(code as u8);
        out.reverse();
    }

    fn reset(&mut self, clear: u32, t: u8) {
        self.t = t;
        self.symbol_bits = clear.trailing_zeros() as usize;
        let slots = usize::from(TABLE_SIZE) << self.symbol_bits;
        if self.table.len() < slots {
            // Inactive contents are ignored; first insertion initializes the whole row.
            self.table.resize(slots, 0);
        }
        self.clear = clear;
        self.next = clear + 2;
        if self.generation == MAX_GENERATION {
            self.children.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
        self.all_t[..clear as usize].fill(0);
        self.all_t[usize::from(t)] = 1;
    }

    #[inline(always)]
    fn has_children(&self, code: u32) -> bool {
        self.children[code as usize] == self.generation
    }

    /// Direct slice of the child-code row for a node known to have children in the current
    /// generation. Callers must check `has_children(code)` first.
    #[inline(always)]
    fn row(&self, code: u32) -> &[u16] {
        debug_assert!(self.has_children(code));
        let start = (code as usize) << self.symbol_bits;
        &self.table[start..start + self.clear as usize]
    }

    #[cfg(test)]
    #[inline(always)]
    fn get(&self, code: u32, symbol: u8) -> u32 {
        debug_assert!(u32::from(symbol) < self.clear);
        if !self.has_children(code) {
            return NONE;
        }
        let entry = self.row(code)[usize::from(symbol)];
        if entry == u16::MAX {
            NONE
        } else {
            u32::from(entry)
        }
    }

    /// Defines the next entry as `string(prev) + first_symbol`, as the decoder does. A string
    /// that already has an entry keeps the older one; the new entry still takes its number.
    fn add(&mut self, prev: u32, first_symbol: u8) {
        debug_assert!(u32::from(first_symbol) < self.clear);
        let code = self.next as usize;
        self.prefix[code] = prev as u16;
        self.suffix[code] = first_symbol;
        self.all_t[code] = if first_symbol == self.t {
            self.all_t[prev as usize]
        } else {
            0
        };
        let row = (prev as usize) << self.symbol_bits;
        if !self.has_children(prev) {
            self.table[row..row + self.clear as usize].fill(u16::MAX);
        }
        let key = row | usize::from(first_symbol);
        if self.table[key] == u16::MAX {
            self.table[key] = code as u16;
        }
        self.children[prev as usize] = self.generation;
        self.next += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// The search

#[derive(Clone, Copy, Default)]
struct Kid {
    d: f32,
    code: u32,
    symbol: u8,
    carry: V3,
}

#[derive(Clone, Copy)]
struct Level {
    kids: [Kid; 17],
    count: usize,
    at: usize,
    code: u32,
    len: u32,
    d: f32,
    x: u32,
    carry: V3,
}

impl Level {
    fn new() -> Level {
        Level {
            kids: [Kid::default(); 17],
            count: 0,
            at: 0,
            code: 0,
            len: 0,
            d: 0.0,
            x: 0,
            carry: [0.0; 3],
        }
    }
}

/// A code that could be emitted at the current position.
#[derive(Clone, Copy, Default)]
struct Cand {
    code: u32,
    len: u32,
    /// `bits + λ · distortion` of the code.
    j: f32,
    /// `j` per covered pixel.
    per_pixel: f32,
    carry: V3,
    x_end: u32,
}

#[derive(Clone, Copy)]
struct LookaheadResult {
    len: u32,
    x_end: u32,
    carry: [u32; 3],
    second: Cand,
}

struct Ctx<'a> {
    n: usize,
    w: u32,
    k: usize,
    field: &'a Field<'a>,
    tables: &'a Tables<'a>,
    lambda: f32,
    /// Share of the error a search branch carries to the next pixel: gain * 7/16.
    carry_share: f32,
    selected_error: bool,
    gain: f32,
    t: u8,
    free: &'a [FreeSymbols],
    distances: &'a Distances,
}

#[derive(Clone, Copy, Default)]
struct FreeSymbols {
    symbols: [u8; 4],
    count: u8,
}

/// This depends on the source, palette and lambda, but not the dictionary or the diffused
/// error. A longest-match walk can revisit a pixel from several starts and lookaheads.
fn free_symbols<const DIFFUSE: bool>(
    field: &Field<'_>,
    tables: &Tables<'_>,
    params: &Params,
    cache: &Distances,
    at: usize,
) -> FreeSymbols {
    let class = field.class[at];
    let mut out = FreeSymbols::default();
    let mut n = 0;
    if class != NO_T && params.lambda * field.screen_error[at] <= params.free_bits {
        out.symbols[n] = params.t;
        n += 1;
    }
    if class != MUST_T {
        let id = field.ids[at] as usize;
        let target = tables.lab[id];
        let weight = field.weight[at];
        let k = params.search.k;
        let fixed = if DIFFUSE { None } else { cache.fixed(id) };
        for (slot, &symbol) in tables.shortlist[id * k..id * k + k].iter().enumerate() {
            if n == out.symbols.len() {
                break;
            }
            let distance = if let Some(fixed) = fixed {
                fixed[slot]
            } else {
                d2(sub(target, tables.palette[usize::from(symbol)]))
            };
            if params.lambda * weight * distance <= params.free_bits {
                out.symbols[n] = symbol;
                n += 1;
            }
        }
    }
    out.count = n as u8;
    out
}

/// The distortion of drawing `symbols` from pixel `i` (the pixel in column `x`, `carry`
/// arriving), the carry leaving, and the column after: None if a pixel may not be drawn as
/// its symbol.
#[allow(clippy::too_many_arguments)]
fn evaluate<const BOUNDED: bool, const DIFFUSE: bool>(
    cx: &Ctx,
    diff: &[V3],
    symbols: &[u8],
    i: usize,
    x: u32,
    carry: V3,
    width: f32,
    ceiling: f32,
) -> Option<(f32, V3, u32)> {
    let mut distortion = 0f32;
    let mut c = carry;
    let mut xx = x;
    for (j, &symbol) in symbols.iter().enumerate() {
        let at = i + j;
        let class = cx.field.class[at];
        if (class == MUST_T && symbol != cx.t) || (class == NO_T && symbol == cx.t) {
            return None;
        }
        if xx == 0 {
            c = [0.0; 3];
        }
        if symbol == cx.t {
            distortion += cx.field.screen_error[at];
            if BOUNDED && (width + cx.lambda * distortion) / symbols.len() as f32 >= ceiling {
                return None;
            }
            c = [0.0; 3];
        } else {
            let id = cx.field.ids[at] as usize;
            let target = cx.tables.lab[id];
            let v = if DIFFUSE {
                let d = diff[at];
                [
                    target[0] + c[0] + d[0],
                    target[1] + c[1] + d[1],
                    target[2] + c[2] + d[2],
                ]
            } else {
                target.map(|value| value + 0.0)
            };
            let e = sub(v, cx.tables.palette[usize::from(symbol)]);
            distortion += cx.field.weight[at] * d2(e);
            // Remaining nonnegative errors cannot lower this candidate's final cost.
            // Use the original rounded expression so equal-cost earlier candidates win.
            if BOUNDED && (width + cx.lambda * distortion) / symbols.len() as f32 >= ceiling {
                return None;
            }
            c = if DIFFUSE && cx.selected_error {
                selected_carry(v, cx.tables.palette[usize::from(symbol)], cx.gain)
            } else if DIFFUSE {
                let near = nearest_error(cx.tables, cx.distances, id, cx.k, v);
                [
                    near[0].clamp(-CLAMP, CLAMP) * cx.carry_share,
                    near[1].clamp(-CLAMP, CLAMP) * cx.carry_share,
                    near[2].clamp(-CLAMP, CLAMP) * cx.carry_share,
                ]
            } else {
                [0.0; 3]
            };
        }
        xx = if xx + 1 == cx.w { 0 } else { xx + 1 };
    }
    Some((distortion, c, xx))
}

/// KwKwK constructs a dictionary string directly, outside the DFS and free-match walks.
/// It must obey the same per-pixel palette shortlist as those walks before it can compete.
fn colours_admissible(cx: &Ctx, at: usize, symbols: &[u8]) -> bool {
    symbols.iter().enumerate().all(|(offset, &symbol)| {
        if symbol == cx.t {
            return true;
        }
        let id = cx.field.ids[at + offset] as usize;
        cx.tables.shortlist[id * cx.k..id * cx.k + cx.k].contains(&symbol)
    })
}

/// Most dictionary nodes the longest-match walk follows at once.
const BEAM: usize = 16;

#[inline(always)]
fn keep_candidate<const GREEDY: bool>(out: &mut Vec<Cand>, best: &mut f32, candidate: Cand) {
    if !GREEDY {
        out.push(candidate);
    } else if candidate.per_pixel < *best {
        *best = candidate.per_pixel;
        if let Some(first) = out.first_mut() {
            *first = candidate;
        } else {
            out.push(candidate);
        }
    } else if out.is_empty() {
        out.push(candidate);
    }
}

/// The longest string the dictionary holds that the pixels from `i` can be drawn as using only
/// free symbols, listed as candidates (a few of the nodes that end it). This is what makes
/// static areas cheap: a run of pixels the screen already shows is one long code however many
/// expansions a search may spend, and with T and a colour both free the walk follows whichever
/// the dictionary extends.
#[allow(clippy::too_many_arguments)]
fn free_match<const T_RUNS: bool, const GREEDY: bool, const DIFFUSE: bool>(
    cx: &Ctx,
    dict: &Dict,
    diff: &[V3],
    out: &mut Vec<Cand>,
    i: usize,
    x0: u32,
    carry0: V3,
    width: f32,
    spell: &mut Vec<u8>,
    best: &mut f32,
) {
    let first = &cx.free[i];
    if first.count == 0 {
        return;
    }
    let mut frontier = [0u32; BEAM];
    let mut next = [0u32; BEAM];
    let mut size = 0;
    for &symbol in &first.symbols[..first.count as usize] {
        frontier[size] = u32::from(symbol);
        size += 1;
    }
    let mut depth = 1usize;
    // With only T free, the frontier is one chain. Accumulate its distortion in the same
    // order as evaluate while walking, rather than expanding and evaluating it again.
    let mut only_t = T_RUNS && size == 1 && frontier[0] == u32::from(cx.t);
    let mut distortion = 0.0f32;
    if only_t {
        distortion += cx.field.screen_error[i];
        while i + depth < cx.n {
            if !dict.has_children(frontier[0]) {
                break;
            }
            let legal = &cx.free[i + depth];
            if legal.count == 0 {
                break;
            }
            if legal.count != 1 || legal.symbols[0] != cx.t {
                only_t = false;
                break;
            }
            let entry = dict.row(frontier[0])[usize::from(cx.t)];
            if entry == u16::MAX {
                break;
            }
            frontier[0] = u32::from(entry);
            distortion += cx.field.screen_error[i + depth];
            depth += 1;
        }
        if only_t {
            if depth > 1 {
                let cost = width + cx.lambda * distortion;
                keep_candidate::<GREEDY>(
                    out,
                    best,
                    Cand {
                        code: frontier[0],
                        len: depth as u32,
                        j: cost,
                        per_pixel: cost / depth as f32,
                        carry: [0.0; 3],
                        x_end: ((x0 as usize + depth) % cx.field.width) as u32,
                    },
                );
            }
            return;
        }
    }
    while i + depth < cx.n {
        if !T_RUNS && !frontier[..size].iter().any(|&node| dict.has_children(node)) {
            break;
        }
        let legal = &cx.free[i + depth];
        if T_RUNS && legal.count == 0 {
            break;
        }
        let mut found = 0;
        'extend: for &node in &frontier[..size] {
            if !dict.has_children(node) {
                continue;
            }
            let row = dict.row(node);
            for &symbol in &legal.symbols[..legal.count as usize] {
                let entry = row[usize::from(symbol)];
                if entry != u16::MAX {
                    next[found] = u32::from(entry);
                    found += 1;
                    if found == BEAM {
                        break 'extend;
                    }
                }
            }
        }
        if found == 0 {
            break;
        }
        std::mem::swap(&mut frontier, &mut next);
        size = found;
        depth += 1;
    }
    if depth == 1 {
        return;
    }
    for &node in &frontier[..size.min(3)] {
        dict.string(node, spell);
        let result = if GREEDY {
            evaluate::<T_RUNS, DIFFUSE>(cx, diff, spell, i, x0, carry0, width, *best)
        } else {
            evaluate::<false, DIFFUSE>(cx, diff, spell, i, x0, carry0, width, *best)
        };
        if let Some((distortion, carry, x_end)) = result {
            let cost = width + cx.lambda * distortion;
            keep_candidate::<GREEDY>(
                out,
                best,
                Cand {
                    code: node,
                    len: depth as u32,
                    j: cost,
                    per_pixel: cost / depth as f32,
                    carry,
                    x_end,
                },
            );
        }
    }
}

/// The error `v` leaves against the nearest entry of colour `id`'s shortlist: what diffusion
/// hands on (see `expand`).
fn nearest_error(tables: &Tables<'_>, cache: &Distances, id: usize, k: usize, v: V3) -> V3 {
    let shortlist = &tables.shortlist[id * k..id * k + k];
    if let Some(&first) = shortlist.first() {
        let error = sub(v, tables.palette[usize::from(first)]);
        // A sum of squares cannot beat zero, and the first entry wins ties.
        if d2(error) == 0.0 {
            return error;
        }
    }
    let mut distances = [0.0; 16];
    if cache.fill(id, v, &mut distances) {
        let mut nearest = f32::MAX;
        let mut error = [0.0; 3];
        for (n, &symbol) in shortlist.iter().enumerate() {
            if distances[n] < nearest {
                nearest = distances[n];
                error = sub(v, tables.palette[usize::from(symbol)]);
            }
        }
        return error;
    }
    let mut nearest = f32::MAX;
    let mut error = [0f32; 3];
    for &symbol in shortlist {
        let e = sub(v, tables.palette[usize::from(symbol)]);
        let d = d2(e);
        if d < nearest {
            nearest = d;
            error = e;
        }
    }
    error
}

/// Lists the symbols that could be drawn at pixel `at` as the kids of `level`, cheapest first.
#[inline(always)]
fn expand<const DIFFUSE: bool>(
    cx: &Ctx,
    dict: &Dict,
    diff: &[V3],
    level: &mut Level,
    at: usize,
    root: bool,
) {
    if !root && !dict.has_children(level.code) {
        level.count = 0;
        level.at = 0;
        return;
    }
    let row = (!root).then(|| dict.row(level.code));
    let class = cx.field.class[at];
    let carry_in = if level.x == 0 { [0.0; 3] } else { level.carry };
    let mut count = 0;
    if class != MUST_T {
        let id = cx.field.ids[at] as usize;
        let shortlist = &cx.tables.shortlist[id * cx.k..id * cx.k + cx.k];
        let mut children = [NONE; 16];
        let mut has_colour = root;
        if let Some(row) = row {
            for (n, &symbol) in shortlist.iter().enumerate() {
                let entry = row[usize::from(symbol)];
                if entry != u16::MAX {
                    children[n] = u32::from(entry);
                    has_colour = true;
                }
            }
        }
        // A dictionary dead end has no colour cost or diffusion state to consume.
        if has_colour {
            let target = cx.tables.lab[id];
            let v = if DIFFUSE {
                let d = diff[at];
                [
                    target[0] + carry_in[0] + d[0],
                    target[1] + carry_in[1] + d[1],
                    target[2] + carry_in[2] + d[2],
                ]
            } else {
                target.map(|value| value + 0.0)
            };
            let weight = cx.field.weight[at];
            // What diffusion carries on is the error the nearest entry would leave (the part no
            // palette can avoid), not the error of a substitution the search chose to pay for.
            let mut distances = [0f32; 16];
            let mut nearest = f32::MAX;
            let mut nearest_error = [0f32; 3];
            let need_nearest = DIFFUSE && !cx.selected_error;
            let fixed = if DIFFUSE {
                None
            } else {
                cx.distances.fixed(id)
            };
            if let Some(fixed) = fixed {
                distances[..cx.k].copy_from_slice(&fixed[..cx.k]);
            } else if !root && !need_nearest {
                for (n, &symbol) in shortlist.iter().enumerate() {
                    if children[n] != NONE {
                        let e = sub(v, cx.tables.palette[usize::from(symbol)]);
                        distances[n] = d2(e);
                    }
                }
            } else if cx.distances.fill(id, v, &mut distances) {
                if need_nearest {
                    if distances[0] == 0.0 {
                        nearest_error = sub(v, cx.tables.palette[usize::from(shortlist[0])]);
                    } else {
                        for (n, &symbol) in shortlist.iter().enumerate() {
                            if distances[n] < nearest {
                                nearest = distances[n];
                                nearest_error = sub(v, cx.tables.palette[usize::from(symbol)]);
                            }
                        }
                    }
                }
            } else {
                for (n, &symbol) in shortlist.iter().enumerate() {
                    let e = sub(v, cx.tables.palette[usize::from(symbol)]);
                    let d = d2(e);
                    distances[n] = d;
                    if need_nearest && d < nearest {
                        nearest = d;
                        nearest_error = e;
                    }
                }
            }
            let carry = if need_nearest {
                [
                    nearest_error[0].clamp(-CLAMP, CLAMP) * cx.carry_share,
                    nearest_error[1].clamp(-CLAMP, CLAMP) * cx.carry_share,
                    nearest_error[2].clamp(-CLAMP, CLAMP) * cx.carry_share,
                ]
            } else {
                [0.0; 3]
            };
            for (n, &symbol) in shortlist.iter().enumerate() {
                let code = if root {
                    u32::from(symbol)
                } else {
                    let c = children[n];
                    if c == NONE {
                        continue;
                    }
                    c
                };
                level.kids[count] = Kid {
                    d: weight * distances[n],
                    code,
                    symbol,
                    carry: if DIFFUSE && cx.selected_error {
                        selected_carry(v, cx.tables.palette[usize::from(symbol)], cx.gain)
                    } else {
                        carry
                    },
                };
                count += 1;
            }
        }
    }
    if class != NO_T {
        let code = match row {
            None => u32::from(cx.t),
            Some(row) => {
                let entry = row[usize::from(cx.t)];
                if entry == u16::MAX {
                    NONE
                } else {
                    u32::from(entry)
                }
            }
        };
        if code != NONE {
            level.kids[count] = Kid {
                d: cx.field.screen_error[at],
                code,
                symbol: cx.t,
                carry: [0.0; 3],
            };
            count += 1;
        }
    }
    // Cheapest first; T before a colour of the same cost (a screen that already shows the
    // pixel is the longer-lived string).
    for a in 1..count {
        let mut b = a;
        while b > 0 {
            let (before, here) = (level.kids[b - 1], level.kids[b]);
            let earlier = here.d < before.d
                || (here.d == before.d && here.symbol == cx.t && before.symbol != cx.t);
            if !earlier {
                break;
            }
            level.kids.swap(b - 1, b);
            b -= 1;
        }
    }
    level.count = count;
    level.at = 0;
}

/// Depth-first search of the dictionary from pixel `i`, within `budget` expansions.
/// `out` keeps the first minimum in greedy mode, or every reached candidate otherwise.
#[allow(clippy::too_many_arguments)]
fn search<const T_RUNS: bool, const GREEDY: bool, const DIFFUSE: bool>(
    cx: &Ctx,
    dict: &Dict,
    diff: &[V3],
    levels: &mut [Level],
    out: &mut Vec<Cand>,
    i: usize,
    x0: u32,
    carry0: V3,
    width: f32,
    budget: usize,
    spell: &mut Vec<u8>,
) {
    out.clear();
    let mut best = f32::MAX;
    {
        let root = &mut levels[0];
        root.code = NONE;
        root.len = 0;
        root.d = 0.0;
        root.x = x0;
        root.carry = carry0;
    }
    expand::<DIFFUSE>(cx, dict, diff, &mut levels[0], i, true);
    let x_next = if x0 + 1 == cx.w { 0 } else { x0 + 1 };
    for j in 0..levels[0].count {
        let kid = levels[0].kids[j];
        let cost = width + cx.lambda * kid.d;
        keep_candidate::<GREEDY>(
            out,
            &mut best,
            Cand {
                code: kid.code,
                len: 1,
                j: cost,
                per_pixel: cost,
                carry: kid.carry,
                x_end: x_next,
            },
        );
    }
    let mut left = budget.saturating_sub(levels[0].count);
    let mut depth = 0usize;
    loop {
        if levels[depth].at >= levels[depth].count {
            if depth == 0 {
                break;
            }
            depth -= 1;
            continue;
        }
        let kid = levels[depth].kids[levels[depth].at];
        levels[depth].at += 1;
        let (len, d, x) = if depth == 0 {
            (1u32, kid.d, x_next)
        } else {
            let level = &levels[depth];
            let x = if level.x + 1 == cx.w { 0 } else { level.x + 1 };
            let (len, d) = (level.len + 1, level.d + kid.d);
            if left == 0 {
                break;
            }
            left -= 1;
            let cost = width + cx.lambda * d;
            keep_candidate::<GREEDY>(
                out,
                &mut best,
                Cand {
                    code: kid.code,
                    len,
                    j: cost,
                    per_pixel: cost / len as f32,
                    carry: kid.carry,
                    x_end: x,
                },
            );
            (len, d, x)
        };
        if left > 0 && i + (len as usize) < cx.n {
            let (_, above) = levels.split_at_mut(depth + 1);
            let next = &mut above[0];
            next.code = kid.code;
            next.len = len;
            next.d = d;
            next.x = x;
            next.carry = kid.carry;
            expand::<DIFFUSE>(cx, dict, diff, next, i + len as usize, false);
            if next.count > 0 {
                depth += 1;
            }
        }
    }
    free_match::<T_RUNS, GREEDY, DIFFUSE>(
        cx, dict, diff, out, i, x0, carry0, width, spell, &mut best,
    );
}

// ---------------------------------------------------------------------------------------------
// The parse

/// Working memory of the parse, reused across frames and probes.
pub(crate) struct Scratch {
    dict: Dict,
    levels: Vec<Level>,
    cands: Vec<Cand>,
    cands2: Vec<Cand>,
    lookahead: Vec<LookaheadResult>,
    diff: Vec<V3>,
    symbols: Vec<u8>,
    prev_symbols: Vec<u8>,
    spell: Vec<u8>,
    free: Vec<FreeSymbols>,
    distances: Distances,
}

impl Scratch {
    pub(crate) fn new() -> Scratch {
        Scratch {
            dict: Dict::new(),
            levels: Vec::new(),
            cands: Vec::with_capacity(256),
            cands2: Vec::with_capacity(256),
            lookahead: Vec::with_capacity(8),
            diff: Vec::new(),
            symbols: Vec::new(),
            prev_symbols: Vec::new(),
            spell: Vec::new(),
            free: Vec::new(),
            distances: Distances::default(),
        }
    }
}

/// With an exact first colour at every drawable pixel, nearest-error diffusion stays zero.
fn zero_diffusion(field: &Field<'_>, tables: &Tables<'_>, params: &Params) -> bool {
    if !(params.gain > 0.0 && params.gain.is_finite() && (params.gain * 7.0 / 16.0).is_finite())
        || params.search.k == 0
        || tables.lab.len() > 512
    {
        return false;
    }
    let mut seen = [0u64; 8];
    for (at, &id) in field.ids.iter().enumerate() {
        if field.class[at] == MUST_T {
            continue;
        }
        let id = id as usize;
        let bit = 1u64 << (id % 64);
        if seen[id / 64] & bit != 0 {
            continue;
        }
        if params.selected_error
            && tables.shortlist[id * params.search.k..(id + 1) * params.search.k]
                .iter()
                .any(|&symbol| tables.palette[usize::from(symbol)] != tables.lab[id])
        {
            return false;
        }
        let symbol = tables.shortlist[id * params.search.k];
        let target = tables.lab[id];
        let colour = tables.palette[usize::from(symbol)];
        if (0..3).any(|channel| !target[channel].is_finite() || target[channel] != colour[channel])
        {
            return false;
        }
        seen[id / 64] |= bit;
    }
    true
}

/// Parses `field` into LZW codes (clear and end codes included) and writes the symbol drawn at
/// every pixel to `indices`.
pub(crate) fn parse_frame(
    scratch: &mut Scratch,
    field: &Field<'_>,
    tables: &Tables<'_>,
    params: &Params,
    stop: Option<&dyn Stop>,
    indices: &mut [u8],
) -> Result<Vec<u16>, Stopped> {
    parse_frame_inner::<true, true>(scratch, field, tables, params, stop, indices)
}

/// Two independent row bands, packed later as one clear-delimited code stream.
/// The lower band starts with a fresh dictionary and no incoming diffusion error.
/// `other` borrows an idle trial workspace; without it the same bands run serially.
pub(crate) fn parse_two_bands(
    scratch: &mut Scratch,
    other: Option<&mut Scratch>,
    field: &Field<'_>,
    tables: &Tables<'_>,
    params: &Params,
    stop: Option<&dyn Stop>,
    indices: &mut [u8],
) -> Result<Vec<u16>, Stopped> {
    let middle = (field.ids.len() / field.width / 2) * field.width;
    if middle == 0 {
        return parse_frame(scratch, field, tables, params, stop, indices);
    }
    if zero_diffusion(field, tables, params) {
        parse_bands_diffusion::<false>(scratch, other, field, tables, params, stop, indices)
    } else {
        parse_bands_diffusion::<true>(scratch, other, field, tables, params, stop, indices)
    }
}

fn parse_bands_diffusion<const DIFFUSE: bool>(
    scratch: &mut Scratch,
    other: Option<&mut Scratch>,
    field: &Field<'_>,
    tables: &Tables<'_>,
    params: &Params,
    stop: Option<&dyn Stop>,
    indices: &mut [u8],
) -> Result<Vec<u16>, Stopped> {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct BandStop<'a> {
        source: Option<&'a dyn Stop>,
        cancelled: AtomicBool,
    }
    impl Stop for BandStop<'_> {
        fn should_stop(&self) -> bool {
            if self.cancelled.load(Ordering::Relaxed) {
                return true;
            }
            if self.source.is_some_and(|source| source.should_stop()) {
                self.cancelled.store(true, Ordering::Relaxed);
                return true;
            }
            false
        }
    }

    let stopped = BandStop {
        source: stop,
        cancelled: AtomicBool::new(false),
    };
    let middle = (field.ids.len() / field.width / 2) * field.width;
    let part = |from, to| Field {
        width: field.width,
        ids: &field.ids[from..to],
        class: &field.class[from..to],
        weight: &field.weight[from..to],
        screen_error: &field.screen_error[from..to],
    };
    let upper = part(0, middle);
    let lower = part(middle, field.ids.len());
    let (upper_indices, lower_indices) = indices.split_at_mut(middle);
    let (first, second) = match other {
        Some(other) => {
            #[cfg(feature = "parallel")]
            {
                rayon::join(
                    || {
                        parse_frame_diffusion::<true, true, DIFFUSE>(
                            scratch,
                            &upper,
                            tables,
                            params,
                            Some(&stopped),
                            upper_indices,
                        )
                    },
                    || {
                        parse_frame_diffusion::<true, true, DIFFUSE>(
                            other,
                            &lower,
                            tables,
                            params,
                            Some(&stopped),
                            lower_indices,
                        )
                    },
                )
            }
            #[cfg(not(feature = "parallel"))]
            {
                (
                    parse_frame_diffusion::<true, true, DIFFUSE>(
                        scratch,
                        &upper,
                        tables,
                        params,
                        Some(&stopped),
                        upper_indices,
                    ),
                    parse_frame_diffusion::<true, true, DIFFUSE>(
                        other,
                        &lower,
                        tables,
                        params,
                        Some(&stopped),
                        lower_indices,
                    ),
                )
            }
        }
        None => (
            parse_frame_diffusion::<true, true, DIFFUSE>(
                scratch,
                &upper,
                tables,
                params,
                Some(&stopped),
                upper_indices,
            ),
            parse_frame_diffusion::<true, true, DIFFUSE>(
                scratch,
                &lower,
                tables,
                params,
                Some(&stopped),
                lower_indices,
            ),
        ),
    };
    let (first, second) = (first?, second?);
    if stopped.should_stop() {
        return Err(Stopped);
    }
    Ok(super::join_bands(first, second, params.min_code_size))
}

fn parse_frame_inner<const BULK_T: bool, const STREAM: bool>(
    scratch: &mut Scratch,
    field: &Field<'_>,
    tables: &Tables<'_>,
    params: &Params,
    stop: Option<&dyn Stop>,
    indices: &mut [u8],
) -> Result<Vec<u16>, Stopped> {
    if BULK_T && zero_diffusion(field, tables, params) {
        parse_frame_diffusion::<BULK_T, STREAM, false>(
            scratch, field, tables, params, stop, indices,
        )
    } else {
        parse_frame_diffusion::<BULK_T, STREAM, true>(scratch, field, tables, params, stop, indices)
    }
}

fn parse_frame_diffusion<const BULK_T: bool, const STREAM: bool, const DIFFUSE: bool>(
    scratch: &mut Scratch,
    field: &Field<'_>,
    tables: &Tables<'_>,
    params: &Params,
    stop: Option<&dyn Stop>,
    indices: &mut [u8],
) -> Result<Vec<u16>, Stopped> {
    let n = field.ids.len();
    let w = field.width;
    let m = params.min_code_size;
    let clear = 1u16 << m;
    let end = clear + 1;
    let k = params.search.k;
    let t = params.t;

    let levels_needed = params.search.budget.max(params.search.lookahead_budget) + 4;
    if scratch.levels.len() < levels_needed {
        scratch.levels.resize(levels_needed, Level::new());
    }
    scratch.diff.clear();
    if DIFFUSE {
        scratch.diff.resize(n, [0.0; 3]);
    }
    let shortlist = &tables.shortlist[..tables.lab.len() * k];
    if DIFFUSE {
        scratch
            .distances
            .prepare(shortlist, tables.palette, k, BULK_T && n >= 4096);
    } else {
        scratch.distances.prepare_fixed(
            shortlist,
            tables.palette,
            tables.lab,
            k,
            BULK_T && n >= 4096,
        );
    }
    scratch.free.clear();
    scratch.free.extend(
        (0..n).map(|at| free_symbols::<DIFFUSE>(field, tables, params, &scratch.distances, at)),
    );
    let Scratch {
        dict,
        levels,
        cands,
        cands2,
        lookahead,
        diff,
        symbols,
        prev_symbols,
        spell,
        free,
        distances,
    } = scratch;

    let carry_share = params.gain * 7.0 / 16.0;
    let cx = Ctx {
        n,
        w: w as u32,
        k,
        field,
        tables,
        lambda: params.lambda,
        carry_share,
        selected_error: params.selected_error,
        gain: params.gain,
        t,
        free,
        distances,
    };

    dict.reset(u32::from(clear), t);
    let mut codes: Vec<u16> = Vec::with_capacity(n / 4 + 16);
    codes.push(clear);
    // Codes since the last clear code.
    let mut emitted = 0u32;
    let mut i = 0usize;
    let mut x = 0u32;
    let mut carry = [0.0f32; 3];
    let mut prev = NONE;
    let mut average = 3.0f32;
    let mut at_full: Option<f32> = None;
    let mut poll_at = 0usize;
    let trace_lookahead = std::env::var_os("TINYGIF_TRACE_LOOKAHEAD").is_some();
    let mut reused_lookaheads = 0usize;
    let mut searched_lookaheads = 0usize;
    prev_symbols.clear();

    while i < n {
        if i >= poll_at {
            if stop.is_some_and(|stop| stop.should_stop()) {
                return Err(Stopped);
            }
            poll_at = (i / w + 1) * w;
        }
        if dict.next >= u32::from(TABLE_SIZE) {
            let clear_now = if params.eager_clear {
                true
            } else {
                match at_full {
                    None => {
                        at_full = Some(average);
                        false
                    }
                    Some(reference) => average > reference * 1.10,
                }
            };
            if clear_now {
                codes.push(clear);
                emitted = 0;
                dict.reset(u32::from(clear), t);
                prev = NONE;
                prev_symbols.clear();
                at_full = None;
            }
        }

        let width = f32::from(code_width(m, emitted));
        if STREAM && params.search.topk <= 1 {
            search::<BULK_T, true, DIFFUSE>(
                &cx,
                dict,
                diff,
                levels,
                cands,
                i,
                x,
                carry,
                width,
                params.search.budget,
                spell,
            );
        } else {
            search::<BULK_T, false, DIFFUSE>(
                &cx,
                dict,
                diff,
                levels,
                cands,
                i,
                x,
                carry,
                width,
                params.search.budget,
                spell,
            );
        }

        // The code the decoder would number next is the previous string followed by its own
        // first symbol (KwKwK).
        if prev != NONE && dict.next < u32::from(TABLE_SIZE) && !prev_symbols.is_empty() {
            let len = prev_symbols.len() + 1;
            // The compact greedy list already holds its first strict minimum. A rounded
            // product strictly below width certifies it cannot lose to width / len.
            let dominated = STREAM
                && params.search.topk <= 1
                && cands
                    .first()
                    .is_some_and(|best| best.per_pixel * (len as f32) < width);
            if i + len <= n && !dominated {
                spell.clear();
                spell.extend_from_slice(prev_symbols);
                spell.push(prev_symbols[0]);
                if colours_admissible(&cx, i, spell) {
                    let ceiling = if params.search.topk <= 1 {
                        cands.first().map_or(f32::MAX, |best| best.per_pixel)
                    } else {
                        f32::INFINITY
                    };
                    if let Some((distortion, c, xx)) =
                        evaluate::<STREAM, DIFFUSE>(&cx, diff, spell, i, x, carry, width, ceiling)
                    {
                        let cost = width + params.lambda * distortion;
                        cands.push(Cand {
                            code: dict.next,
                            len: len as u32,
                            j: cost,
                            per_pixel: cost / len as f32,
                            carry: c,
                            x_end: xx,
                        });
                    }
                }
            }
        }

        // Choose: least cost per pixel, after a lookahead over the best few.
        let mut chosen = 0usize;
        if params.search.topk <= 1 || cands.len() == 1 {
            let mut best = f32::MAX;
            for (q, c) in cands.iter().enumerate() {
                if c.per_pixel < best {
                    best = c.per_pixel;
                    chosen = q;
                }
            }
        } else {
            let top = params.search.topk.min(cands.len());
            if cands.len() > top {
                cands.select_nth_unstable_by(top - 1, |a, b| {
                    a.per_pixel
                        .partial_cmp(&b.per_pixel)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.code.cmp(&b.code))
                });
            }
            // Make the order among equals independent of the selection's internals.
            cands[..top].sort_by(|a, b| {
                a.per_pixel
                    .partial_cmp(&b.per_pixel)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.code.cmp(&b.code))
            });
            let mut best = f32::MAX;
            lookahead.clear();
            for (q, &c) in cands[..top].iter().enumerate() {
                let score = if i + c.len as usize >= n {
                    c.per_pixel
                } else {
                    let carry = c.carry.map(f32::to_bits);
                    let second = if let Some(previous) = lookahead.iter().find(|previous| {
                        previous.len == c.len
                            && previous.x_end == c.x_end
                            && previous.carry == carry
                    }) {
                        if trace_lookahead {
                            reused_lookaheads += 1;
                        }
                        previous.second
                    } else {
                        let next_width = f32::from(code_width(m, emitted + 1));
                        search::<BULK_T, STREAM, DIFFUSE>(
                            &cx,
                            dict,
                            diff,
                            levels,
                            cands2,
                            i + c.len as usize,
                            c.x_end,
                            c.carry,
                            next_width,
                            params.search.lookahead_budget,
                            spell,
                        );
                        let mut second = Cand {
                            per_pixel: f32::MAX,
                            ..Default::default()
                        };
                        for c2 in cands2.iter() {
                            if c2.per_pixel < second.per_pixel {
                                second = *c2;
                            }
                        }
                        lookahead.push(LookaheadResult {
                            len: c.len,
                            x_end: c.x_end,
                            carry,
                            second,
                        });
                        if trace_lookahead {
                            searched_lookaheads += 1;
                        }
                        second
                    };
                    (c.j + second.j) / (c.len + second.len) as f32
                };
                if score < best {
                    best = score;
                    chosen = q;
                }
            }
        }
        let pick = cands[chosen];

        // The symbols the chosen code stands for.
        symbols.clear();
        if pick.code == dict.next && prev != NONE {
            symbols.extend_from_slice(prev_symbols);
            symbols.push(prev_symbols[0]);
        } else {
            let mut code = pick.code;
            while code >= u32::from(clear) + 2 {
                symbols.push(dict.suffix[code as usize]);
                code = u32::from(dict.prefix[code as usize]);
            }
            symbols.push(code as u8);
            symbols.reverse();
        }
        debug_assert_eq!(symbols.len() as u32, pick.len);

        codes.push(pick.code as u16);
        let per_pixel_bits = width / pick.len as f32;
        average += (per_pixel_bits - average) * (1.0 / 16.0);
        emitted += 1;
        if prev != NONE && dict.next < u32::from(TABLE_SIZE) {
            dict.add(prev, symbols[0]);
        }

        // T leaves the screen and diffusion plane alone and resets row carry. An all-T
        // code can commit its indices in bulk; mixed codes keep the per-pixel diffusion loop.
        if !DIFFUSE {
            indices[i..i + symbols.len()].copy_from_slice(symbols);
            carry = [0.0; 3];
            x = ((x as usize + symbols.len()) % w) as u32;
        } else if BULK_T && symbols.len() >= 8 && dict.all_t[pick.code as usize] != 0 {
            indices[i..i + symbols.len()].fill(t);
            carry = [0.0; 3];
            x = ((x as usize + symbols.len()) % w) as u32;
        } else {
            let mut c = carry;
            let mut xx = x;
            for (j, &symbol) in symbols.iter().enumerate() {
                let at = i + j;
                if xx == 0 {
                    c = [0.0; 3];
                }
                if symbol == t {
                    c = [0.0; 3];
                } else {
                    let id = field.ids[at] as usize;
                    let target = tables.lab[id];
                    let d = diff[at];
                    let v = [
                        target[0] + c[0] + d[0],
                        target[1] + c[1] + d[1],
                        target[2] + c[2] + d[2],
                    ];
                    let e = if params.selected_error {
                        sub(v, tables.palette[usize::from(symbol)])
                    } else {
                        nearest_error(tables, cx.distances, id, k, v)
                    };
                    let share = [
                        e[0].clamp(-CLAMP, CLAMP) * params.gain,
                        e[1].clamp(-CLAMP, CLAMP) * params.gain,
                        e[2].clamp(-CLAMP, CLAMP) * params.gain,
                    ];
                    c = [
                        share[0] * (7.0 / 16.0),
                        share[1] * (7.0 / 16.0),
                        share[2] * (7.0 / 16.0),
                    ];
                    let below = at + w;
                    if below < n {
                        for q in 0..3 {
                            if xx > 0 {
                                diff[below - 1][q] += share[q] * (3.0 / 16.0);
                            }
                            diff[below][q] += share[q] * (5.0 / 16.0);
                            if (xx as usize) + 1 < w {
                                diff[below + 1][q] += share[q] * (1.0 / 16.0);
                            }
                        }
                    }
                }
                indices[at] = symbol;
                xx = if xx + 1 == cx.w { 0 } else { xx + 1 };
            }
            carry = c;
            x = xx;
        }
        i += pick.len as usize;
        std::mem::swap(prev_symbols, symbols);
        prev = pick.code;
    }
    codes.push(end);
    if trace_lookahead {
        eprintln!(
            "rd lookahead frame pixels={} reused={} searched={}",
            n, reused_lookaheads, searched_lookaheads
        );
    }
    Ok(codes)
}


#[cfg(test)]
mod tests;
