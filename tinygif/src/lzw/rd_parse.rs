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
mod tests {
    use super::*;
    use crate::lzw::pack;
    use crate::testutil::{decode_indices, Rng};

    #[test]
    fn selected_symbol_carry_agrees_between_expansion_and_evaluation() {
        let field = Field {
            width: 3,
            ids: &[0, 0, 0],
            class: &[FREE, MUST_T, NO_T],
            weight: &[1.0; 3],
            screen_error: &[0.0; 3],
        };
        let tables = Tables {
            lab: &[[50.0, 0.0, 0.0]],
            shortlist: &[0, 1],
            palette: &[[50.0, 0.0, 0.0], [70.0, -40.0, 3.0]],
        };
        let distances = Distances::default();
        let cx = Ctx {
            n: 3,
            w: 3,
            k: 2,
            field: &field,
            tables: &tables,
            lambda: 1.0,
            gain: 0.6,
            carry_share: 0.6 * 7.0 / 16.0,
            selected_error: true,
            t: 2,
            free: &[],
            distances: &distances,
        };
        let mut dict = Dict::new();
        dict.reset(4, 2);
        let mut level = Level::new();
        let diff = [[0.0; 3]; 3];
        expand::<true>(&cx, &dict, &diff, &mut level, 0, true);
        for kid in &level.kids[..level.count] {
            let (_, carry, _) = evaluate::<false, true>(
                &cx,
                &diff,
                &[kid.symbol],
                0,
                0,
                [0.0; 3],
                3.0,
                f32::INFINITY,
            )
            .unwrap();
            assert_eq!(carry, kid.carry);
        }
        let changed = level.kids[..level.count]
            .iter()
            .find(|kid| kid.symbol == 1)
            .unwrap();
        for (actual, expected) in changed.carry.iter().zip([-3.9375, 3.9375, -0.7875]) {
            assert!((actual - expected).abs() < 0.000001);
        }
        assert_eq!(
            level.kids[..level.count]
                .iter()
                .find(|kid| kid.symbol == 0)
                .unwrap()
                .carry,
            [0.0; 3]
        );
        let (_, carry, _) =
            evaluate::<false, true>(&cx, &diff, &[1, 2], 0, 0, [0.0; 3], 3.0, f32::INFINITY)
                .unwrap();
        assert_eq!(carry, [0.0; 3]);
        assert!(
            evaluate::<false, true>(&cx, &diff, &[1], 1, 1, [0.0; 3], 3.0, f32::INFINITY).is_none()
        );
        assert!(
            evaluate::<false, true>(&cx, &diff, &[2], 2, 2, [0.0; 3], 3.0, f32::INFINITY).is_none()
        );
        let params = Params {
            lambda: 1.0,
            gain: 0.6,
            selected_error: true,
            min_code_size: 2,
            t: 2,
            eager_clear: false,
            search: Search::new(2, 16, 1),
            free_bits: 0.5,
        };
        assert!(!zero_diffusion(&field, &tables, &params));
    }

    #[test]
    fn direct_dictionary_keeps_first_entry_and_clears_by_generation() {
        let mut dict = Dict::new();
        dict.reset(4, 3);
        assert_eq!(dict.table.len(), usize::from(TABLE_SIZE) * 4);
        assert_eq!(dict.get(1, 2), NONE);
        assert!(!dict.has_children(1));
        dict.add(1, 2);
        assert_eq!(dict.get(1, 2), 6);
        assert!(dict.has_children(1));
        dict.add(1, 2);
        assert_eq!(dict.get(1, 2), 6);
        dict.add(6, 3);
        assert_eq!(dict.get(6, 3), 8);
        dict.reset(4, 3);
        assert_eq!(dict.get(1, 2), NONE);
        assert_eq!(dict.get(6, 3), NONE);
        assert!(!dict.has_children(1));
        assert!(!dict.has_children(6));
        dict.add(1, 2);
        assert_eq!(dict.get(1, 2), 6);
        assert!(dict.has_children(1));

        dict.reset(16, 15);
        assert_eq!(dict.table.len(), usize::from(TABLE_SIZE) * 16);
        assert_eq!(dict.get(1, 2), NONE);
        dict.add(1, 2);
        assert_eq!(dict.get(1, 2), 18);
        dict.reset(4, 3);
        assert_eq!(dict.get(1, 2), NONE);
        assert!(!dict.has_children(1));
        dict.add(1, 2);
        assert_eq!(dict.get(1, 2), 6);

        dict.generation = MAX_GENERATION;
        dict.reset(4, 3);
        assert_eq!(dict.generation, 1);
        assert_eq!(dict.get(1, 2), NONE);
        assert!(!dict.has_children(1));
    }

    #[test]
    fn dictionary_rows_match_first_entry_maps_across_width_changes_and_wraps() {
        use std::collections::{HashMap, HashSet};
        let mut dict = Dict::new();
        let mut rng = Rng(0xD1C7);
        for round in 0..48 {
            let clear = 1 << (2 + (round * 5) % 7);
            if round % 9 == 0 {
                dict.generation = MAX_GENERATION;
            }
            dict.reset(clear, (clear - 1) as u8);
            let mut expected = HashMap::new();
            let mut parents = HashSet::new();
            while dict.next < u32::from(TABLE_SIZE) {
                let mut prefix = rng.next() as u32 % dict.next;
                if prefix == clear || prefix == clear + 1 {
                    prefix = 0;
                }
                let symbol = (rng.next() as u32 % clear) as u8;
                expected.entry((prefix, symbol)).or_insert(dict.next);
                parents.insert(prefix);
                dict.add(prefix, symbol);
                for (code, suffix) in [
                    (prefix, symbol),
                    (0, symbol),
                    (4095, symbol),
                    (prefix, ((u32::from(symbol) + 1) % clear) as u8),
                ] {
                    assert_eq!(
                        dict.get(code, suffix),
                        expected.get(&(code, suffix)).copied().unwrap_or(NONE)
                    );
                    assert_eq!(dict.has_children(code), parents.contains(&code));
                }
            }
        }
        assert!(dict.table.capacity() * std::mem::size_of::<u16>() <= 2 * 1024 * 1024);
    }

    #[test]
    fn dictionary_transparency_matches_the_defined_strings() {
        let mut rng = Rng(257);
        let mut dict = Dict::new();
        let mut string = Vec::new();
        for (clear, t) in [(4, 3), (16, 7), (256, 255), (256, 0), (4, 1)] {
            dict.reset(clear, t);
            for _ in 0..10000 {
                if dict.next == u32::from(TABLE_SIZE) {
                    dict.reset(clear, t);
                }
                let entry = rng.below(u64::from(dict.next - 2)) as u32;
                let prev = if entry < clear { entry } else { entry + 2 };
                let suffix = rng.below(u64::from(clear)) as u8;
                dict.add(prev, suffix);
                let code = dict.next - 1;
                dict.string(code, &mut string);
                let expected = u8::from(string.iter().all(|&symbol| symbol == t));
                assert_eq!(dict.all_t[code as usize], expected);
            }
        }
    }

    /// A palette of `colours` grey-ish entries, T after them, and a field of random pixels.
    struct Setup {
        lab: Vec<V3>,
        shortlist: Vec<u8>,
        palette: Vec<V3>,
        ids: Vec<u32>,
        class: Vec<u8>,
        weight: Vec<f32>,
        screen_error: Vec<f32>,
        t: u8,
        mcs: u8,
    }

    #[test]
    fn row_bands_decode_and_match_serial_execution() {
        let (width, height) = (129usize, 65usize);
        let mut rng = Rng(0xBAAD_C001);
        let s = setup(&mut rng, width * height, width, 31, 3, 5);
        let field = Field {
            width,
            ids: &s.ids,
            class: &s.class,
            weight: &s.weight,
            screen_error: &s.screen_error,
        };
        let tables = Tables {
            lab: &s.lab,
            shortlist: &s.shortlist,
            palette: &s.palette,
        };
        for eager_clear in [false, true] {
            for lambda in [0.0, 0.03, 1.2] {
                let params = Params {
                    selected_error: false,
                    lambda,
                    gain: 0.75,
                    min_code_size: s.mcs,
                    t: s.t,
                    eager_clear,
                    search: Search::new(3, 48, 4),
                    free_bits: 0.8,
                };
                let run = |paired: bool| {
                    let mut first = Scratch::new();
                    let mut second = Scratch::new();
                    let mut indices = vec![255; s.ids.len()];
                    let codes = parse_two_bands(
                        &mut first,
                        paired.then_some(&mut second),
                        &field,
                        &tables,
                        &params,
                        None,
                        &mut indices,
                    )
                    .unwrap();
                    assert_eq!(
                        decode_indices(&codes, s.mcs, width as u16, height as u16).unwrap(),
                        indices
                    );
                    for (&class, &index) in s.class.iter().zip(&indices) {
                        assert!(index <= s.t);
                        if class == MUST_T {
                            assert_eq!(index, s.t);
                        } else if class == NO_T {
                            assert_ne!(index, s.t);
                        }
                    }
                    (codes, indices)
                };
                let serial = run(false);
                #[cfg(feature = "parallel")]
                for threads in [1, 4] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    assert_eq!(serial, pool.install(|| run(true)));
                }
                #[cfg(not(feature = "parallel"))]
                assert_eq!(serial, run(true));
            }
        }
    }

    #[test]
    fn row_bands_share_a_latched_stop_request() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct Pulse(AtomicUsize);
        impl Stop for Pulse {
            fn should_stop(&self) -> bool {
                self.0.fetch_add(1, Ordering::Relaxed) == 2
            }
        }
        let mut rng = Rng(0x570F_BAAD);
        let s = setup(&mut rng, 129 * 65, 129, 15, 3, 5);
        let field = Field {
            width: 129,
            ids: &s.ids,
            class: &s.class,
            weight: &s.weight,
            screen_error: &s.screen_error,
        };
        let tables = Tables {
            lab: &s.lab,
            shortlist: &s.shortlist,
            palette: &s.palette,
        };
        let params = Params {
            selected_error: false,
            lambda: 0.3,
            gain: 0.75,
            min_code_size: s.mcs,
            t: s.t,
            eager_clear: false,
            search: Search::new(3, 48, 4),
            free_bits: 0.8,
        };
        let pulse = Pulse(AtomicUsize::new(0));
        let result = parse_two_bands(
            &mut Scratch::new(),
            Some(&mut Scratch::new()),
            &field,
            &tables,
            &params,
            Some(&pulse),
            &mut vec![0; s.ids.len()],
        );
        assert!(result.is_err());
        assert!(pulse.0.load(Ordering::Relaxed) >= 3);
    }

    fn setup(rng: &mut Rng, n: usize, _width: usize, colours: usize, k: usize, runs: u64) -> Setup {
        let palette_len = colours + 1;
        let mut palette: Vec<V3> = (0..colours)
            .map(|i| {
                [
                    (i * 100 / colours) as f32,
                    (i % 7) as f32 - 3.0,
                    (i % 5) as f32 - 2.0,
                ]
            })
            .collect();
        palette.push([0.0; 3]);
        // Source colours: palette entries plus noise, as ids into a table of 64 colours.
        let source: Vec<V3> = (0..64)
            .map(|_| {
                let base = palette[rng.below(colours as u64) as usize];
                [
                    base[0] + rng.below(5) as f32 * 0.3,
                    base[1] + 0.5,
                    base[2] - 0.5,
                ]
            })
            .collect();
        let mut lab = vec![[0.0; 3]];
        lab.extend(source.iter().copied());
        let mut shortlist = vec![0u8; lab.len() * k];
        for id in 1..lab.len() {
            let mut order: Vec<usize> = (0..colours).collect();
            order.sort_by(|&a, &b| {
                d2(sub(lab[id], palette[a]))
                    .partial_cmp(&d2(sub(lab[id], palette[b])))
                    .unwrap()
            });
            for q in 0..k {
                shortlist[id * k + q] = order[q] as u8;
            }
        }
        let mut ids = Vec::with_capacity(n);
        let mut class = Vec::with_capacity(n);
        let mut id = 1u32;
        for _ in 0..n {
            if rng.below(runs) == 0 {
                id = 1 + rng.below(64) as u32;
            }
            ids.push(id);
            class.push(match rng.below(10) {
                0 => NO_T,
                1..=4 => FREE,
                _ => FREE,
            });
        }
        // Some transparent pixels.
        for p in 0..n {
            if rng.below(40) == 0 {
                ids[p] = 0;
                class[p] = MUST_T;
            }
        }
        Setup {
            lab,
            shortlist,
            palette,
            ids,
            class,
            weight: (0..n).map(|_| 1.0).collect(),
            screen_error: (0..n).map(|_| 3.0 + rng.below(20) as f32).collect(),
            t: colours as u8,
            mcs: crate::lzw::min_code_size(palette_len),
        }
    }

    fn run(
        setup: &Setup,
        width: usize,
        lambda: f32,
        search: Search,
        eager: bool,
    ) -> (Vec<u16>, Vec<u8>) {
        let field = Field {
            width,
            ids: &setup.ids,
            class: &setup.class,
            weight: &setup.weight,
            screen_error: &setup.screen_error,
        };
        let tables = Tables {
            lab: &setup.lab,
            shortlist: &setup.shortlist,
            palette: &setup.palette,
        };
        let params = Params {
            selected_error: false,
            lambda,
            gain: 0.6,
            min_code_size: setup.mcs,
            t: setup.t,
            eager_clear: eager,
            search,
            free_bits: 0.5,
        };
        let mut scratch = Scratch::new();
        let mut indices = vec![0u8; setup.ids.len()];
        let codes =
            parse_frame(&mut scratch, &field, &tables, &params, None, &mut indices).unwrap();
        (codes, indices)
    }

    fn assert_decodes_to(codes: &[u16], mcs: u8, width: usize, indices: &[u8]) {
        let height = indices.len() / width;
        let decoded = decode_indices(codes, mcs, width as u16, height as u16).expect("decodes");
        assert_eq!(
            decoded, indices,
            "the decoder reads the symbols the parse chose"
        );
    }

    #[test]
    fn greedy_candidates_keep_the_first_tie_and_the_initial_unordered_candidate() {
        let cases: &[(&[f32], u32)] = &[
            (&[1.0, 1.0, 0.5, 0.5], 2),
            (&[f32::NAN, f32::MAX, f32::INFINITY], 0),
            (&[f32::NAN, 2.0, 2.0, f32::NAN], 1),
            (&[f32::INFINITY, f32::MAX, f32::MAX], 0),
            (&[f32::MAX, f32::INFINITY, 1.0], 2),
            (&[0.0, -0.0], 0),
            (&[-0.0, 0.0], 0),
            (
                &[
                    f32::INFINITY,
                    f32::NAN,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ],
                2,
            ),
        ];
        for &(scores, expected) in cases {
            let mut out = Vec::new();
            let mut best = f32::MAX;
            for (code, &per_pixel) in scores.iter().enumerate() {
                keep_candidate::<true>(
                    &mut out,
                    &mut best,
                    Cand {
                        code: code as u32,
                        per_pixel,
                        ..Default::default()
                    },
                );
            }
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].code, expected);
            assert_eq!(
                out[0].per_pixel.to_bits(),
                scores[expected as usize].to_bits()
            );
        }
    }

    #[test]
    fn transparent_walk_and_commit_match_the_reference() {
        for (seed, width, colours) in [(81, 31, 3), (82, 128, 31), (83, 257, 255)] {
            let mut rng = Rng(seed);
            let n = width * 700;
            let mut s = setup(&mut rng, n, width, colours, 3, 1);
            for at in 0..n {
                // Fill and clear dictionaries, then cross rows with long mandatory runs.
                // Positive-error T and optional T delimit other runs.
                let p = at % 32768;
                s.class[at] = match p {
                    0..10000 => NO_T,
                    18250..19001 => MUST_T,
                    19001..23000 => FREE,
                    _ => MUST_T,
                };
                s.screen_error[at] = if (18250..19001).contains(&p) {
                    (1 + p % 7) as f32 * 0.037
                } else {
                    0.0
                };
            }
            let field = Field {
                width,
                ids: &s.ids,
                class: &s.class,
                weight: &s.weight,
                screen_error: &s.screen_error,
            };
            let tables = Tables {
                lab: &s.lab,
                shortlist: &s.shortlist,
                palette: &s.palette,
            };
            for eager_clear in [false, true] {
                for topk in [1, 4] {
                    for free_bits in [-0.1, 0.5] {
                        for lambda in [0.02, 2.0] {
                            let params = Params {
                                selected_error: false,
                                lambda,
                                gain: 0.6,
                                min_code_size: s.mcs,
                                t: s.t,
                                eager_clear,
                                search: Search::new(3, 16, topk),
                                free_bits,
                            };
                            let mut reference = vec![0; n];
                            let mut optimized = vec![0; n];
                            let before = parse_frame_inner::<false, false>(
                                &mut Scratch::new(),
                                &field,
                                &tables,
                                &params,
                                None,
                                &mut reference,
                            )
                            .unwrap();
                            let after = parse_frame_inner::<true, true>(
                                &mut Scratch::new(),
                                &field,
                                &tables,
                                &params,
                                None,
                                &mut optimized,
                            )
                            .unwrap();
                            assert_eq!(
                            before, after,
                            "seed {seed}, eager {eager_clear}, topk {topk}, free {free_bits}, lambda {lambda}"
                        );
                            assert_eq!(reference, optimized);
                            assert_decodes_to(&after, s.mcs, width, &optimized);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parse_streams_match_the_reference_fingerprints() {
        // Codes, chosen pixels and packing are deterministic, including carry, tie-breaking,
        // dictionary clears and the per-pixel shortlist rule for KwKwK.
        let hash = |bytes: Vec<u8>| {
            bytes.into_iter().fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            })
        };
        let mut actual = Vec::new();
        for (seed, colours, k, lambda) in [(1, 3, 2, 0.5), (3, 40, 8, 1.0), (5, 255, 16, 0.05)] {
            let mut rng = Rng(seed);
            let s = setup(&mut rng, 37 * 540, 37, colours, k, 5);
            for (budget, top, eager) in [(16, 1, false), (48, 4, true), (128, 8, false)] {
                let (codes, indices) = run(&s, 37, lambda, Search::new(k, budget, top), eager);
                actual.push((
                    hash(codes.iter().flat_map(|c| c.to_le_bytes()).collect()),
                    hash(indices),
                    hash(pack(&codes, s.mcs)),
                ));
            }
        }
        assert_eq!(
            actual,
            vec![
                (
                    2693054804693132842,
                    18296693258146014300,
                    2522494144700131681
                ),
                (
                    9184388554123923128,
                    6700404364791353910,
                    10298315202447662332
                ),
                (996328560035253758, 5533536030534769043, 6247551267012592212),
                (11219077561305664743, 265152812095728451, 368353634065397810),
                (
                    15963802266141179970,
                    4528258749610142384,
                    18068798841097783763
                ),
                (
                    13082378458305661351,
                    16243353008350259779,
                    13515565008819924219
                ),
                (
                    8765184913028117802,
                    14857482379360521147,
                    15464904820853478770
                ),
                (
                    5053090514810923594,
                    3956752622688862759,
                    10729680436187894702
                ),
                (
                    2717628418433493609,
                    1660538777745355992,
                    10735030243499559243
                )
            ]
        );
    }

    #[test]
    fn what_the_parse_chose_is_what_a_decoder_reads() {
        for (seed, colours, k, lambda) in [
            (1u64, 3usize, 2usize, 0.5f32),
            (2, 14, 4, 0.3),
            (3, 40, 8, 1.0),
            (4, 100, 8, 3.0),
            (5, 255, 16, 0.05),
        ] {
            let mut rng = Rng(seed);
            let width = 37;
            let s = setup(&mut rng, 37 * 540, width, colours, k.min(colours), 5);
            for (search, eager) in [
                (Search::new(k.min(colours), 16, 1), false),
                (Search::new(k.min(colours), 48, 4), true),
                (Search::new(k.min(colours), 128, 8), false),
            ] {
                let (codes, indices) = run(&s, width, lambda, search, eager);
                assert_decodes_to(&codes, s.mcs, width, &indices);
                // The classes and the per-pixel shortlist are respected, even by KwKwK.
                for (p, &symbol) in indices.iter().enumerate() {
                    match s.class[p] {
                        MUST_T => assert_eq!(symbol, s.t),
                        NO_T => assert_ne!(symbol, s.t),
                        _ => {}
                    }
                    if symbol != s.t {
                        let id = s.ids[p] as usize;
                        assert!(
                            s.shortlist[id * search.k..id * search.k + search.k].contains(&symbol),
                            "colour {symbol} at {p} is outside the source colour's shortlist"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn full_tables_clears_and_runs_survive() {
        // Long frames with few colours fill the dictionary many times over.
        let mut rng = Rng(77);
        let width = 64;
        let s = setup(&mut rng, 64 * 4700, width, 3, 3, 30);
        for eager in [true, false] {
            let (codes, indices) = run(&s, width, 0.4, Search::new(3, 48, 4), eager);
            assert_decodes_to(&codes, s.mcs, width, &indices);
            let clears = codes.iter().filter(|&&c| c == 1u16 << s.mcs).count();
            if eager {
                assert!(clears > 1, "eager clears after the table fills");
            }
        }
    }

    #[test]
    fn a_higher_lambda_spends_more_bits_for_less_error() {
        let mut rng = Rng(9);
        let width = 50;
        let s = setup(&mut rng, 50 * 600, width, 60, 8, 3);
        let search = Search::new(8, 48, 4);
        let error = |indices: &[u8]| -> f64 {
            indices
                .iter()
                .enumerate()
                .map(|(p, &symbol)| {
                    if symbol == s.t {
                        f64::from(s.screen_error[p])
                    } else {
                        f64::from(d2(sub(
                            s.lab[s.ids[p] as usize],
                            s.palette[usize::from(symbol)],
                        )))
                    }
                })
                .sum()
        };
        let (low_codes, low) = run(&s, width, 0.02, search, false);
        let (high_codes, high) = run(&s, width, 20.0, search, false);
        assert!(pack(&high_codes, s.mcs).len() >= pack(&low_codes, s.mcs).len());
        assert!(error(&high) <= error(&low));
    }

    #[test]
    fn cached_free_choices_match_uncached_costs_at_float_edges() {
        let mut palette: Vec<V3> = (0..16)
            .map(|i| [i as f32 * 0.25, i as f32 - 7.0, i as f32 * -0.125])
            .collect();
        palette[0] = [-0.0, 0.0, -0.0];
        palette[1] = palette[0];
        let lab = [
            [-0.0, -0.0, 0.0],
            [f32::from_bits(1), 0.0, 0.0],
            [0.5, -0.25, 2.0],
            [f32::MAX, 0.0, 0.0],
            palette[5],
            [f32::NAN, 0.0, 0.0],
        ];
        let ids = [0, 1, 2, 3, 4, 5];
        let classes = [FREE, NO_T, MUST_T, FREE, NO_T, FREE];
        let screen = [0.0, 0.5, 1.0, 3.0, f32::INFINITY, f32::NAN];
        for k in [4, 7, 8, 15, 16] {
            let shortlist: Vec<u8> = (0..lab.len() * k).map(|n| (n % 16) as u8).collect();
            let tables = Tables {
                lab: &lab,
                shortlist: &shortlist,
                palette: &palette,
            };
            let mut cache = Distances::default();
            cache.prepare_fixed(&shortlist, &palette, &lab, k, true);
            for weight in [0.0, f32::MIN_POSITIVE, 0.125, 1.0, 7.5] {
                let weights = [weight; 6];
                let field = Field {
                    width: 3,
                    ids: &ids,
                    class: &classes,
                    weight: &weights,
                    screen_error: &screen,
                };
                for lambda in [0.0, 0.02, 2.0, 64.0, f32::INFINITY] {
                    let params = Params {
                        selected_error: false,
                        lambda,
                        gain: 0.6,
                        min_code_size: 5,
                        t: 16,
                        eager_clear: false,
                        search: Search::new(k, 48, 4),
                        free_bits: 0.5,
                    };
                    for at in 0..ids.len() {
                        let reference = free_symbols::<true>(&field, &tables, &params, &cache, at);
                        let actual = free_symbols::<false>(&field, &tables, &params, &cache, at);
                        assert_eq!(reference.symbols, actual.symbols);
                        assert_eq!(reference.count, actual.count);
                    }
                }
            }
        }
    }

    #[test]
    fn exact_shortlists_preserve_the_full_diffusion_parse() {
        let mut rng = Rng(0x0D1F_F051);
        let mut before = Scratch::new();
        let mut after = Scratch::new();
        for (width, height) in [(3, 7), (37, 140)] {
            let n = width * height;
            for k in [4, 8, 16] {
                let mut s = setup(&mut rng, n, width, 63, k, 3);
                s.ids[0] = 1;
                s.class[0] = NO_T;
                s.palette[0] = [-0.0, 0.0, -0.0];
                s.palette[1] = s.palette[0];
                for (at, weight) in s.weight.iter_mut().enumerate() {
                    *weight = [0.0, 0.125, 0.5, 1.0, 1.25, 2.0, 7.5][at % 7];
                }
                for id in 1..s.lab.len() {
                    s.lab[id] = s.palette[usize::from(s.shortlist[id * k])];
                }
                s.lab[0] = [f32::NAN; 3]; // Only MustT pixels use this id.
                for (lambda, topk, eager_clear) in
                    [(0.02, 1, false), (2.0, 4, false), (64.0, 1, true)]
                {
                    let params = Params {
                        selected_error: false,
                        lambda,
                        gain: 0.6,
                        min_code_size: s.mcs,
                        t: s.t,
                        eager_clear,
                        search: Search::new(k, 48, topk),
                        free_bits: 0.5,
                    };
                    let field = Field {
                        width,
                        ids: &s.ids,
                        class: &s.class,
                        weight: &s.weight,
                        screen_error: &s.screen_error,
                    };
                    let tables = Tables {
                        lab: &s.lab,
                        shortlist: &s.shortlist,
                        palette: &s.palette,
                    };
                    assert!(zero_diffusion(&field, &tables, &params));
                    let mut reference = vec![0; n];
                    let mut optimized = vec![0; n];
                    let reference_codes = parse_frame_diffusion::<true, true, true>(
                        &mut before,
                        &field,
                        &tables,
                        &params,
                        None,
                        &mut reference,
                    )
                    .unwrap();
                    let actual_codes = parse_frame_inner::<true, true>(
                        &mut after,
                        &field,
                        &tables,
                        &params,
                        None,
                        &mut optimized,
                    )
                    .unwrap();
                    assert_eq!(reference_codes, actual_codes);
                    assert_eq!(reference, optimized);
                    assert_decodes_to(&actual_codes, s.mcs, width, &optimized);
                    assert!(after.diff.is_empty());
                    for gain in [0.0, -0.0, -0.5, f32::MAX, f32::INFINITY, f32::NAN] {
                        let other = Params { gain, ..params };
                        assert!(!zero_diffusion(&field, &tables, &other));
                    }
                }
                // A nonzero component cannot be discarded even if its square underflows.
                let first = usize::from(s.shortlist[k]);
                s.palette[first] = [0.0; 3];
                s.lab[1] = [f32::from_bits(1), 0.0, 0.0];
                let field = Field {
                    width,
                    ids: &s.ids,
                    class: &s.class,
                    weight: &s.weight,
                    screen_error: &s.screen_error,
                };
                let tables = Tables {
                    lab: &s.lab,
                    shortlist: &s.shortlist,
                    palette: &s.palette,
                };
                let params = Params {
                    selected_error: false,
                    lambda: 2.0,
                    gain: 0.6,
                    min_code_size: s.mcs,
                    t: s.t,
                    eager_clear: false,
                    search: Search::new(k, 48, 4),
                    free_bits: 0.5,
                };
                assert!(!zero_diffusion(&field, &tables, &params));
                // Reusing zero-path scratch must restore a fresh plane on the full path.
                let mut reference = vec![0; n];
                let mut optimized = vec![0; n];
                let reference_codes = parse_frame_diffusion::<true, true, true>(
                    &mut before,
                    &field,
                    &tables,
                    &params,
                    None,
                    &mut reference,
                )
                .unwrap();
                let actual_codes = parse_frame_inner::<true, true>(
                    &mut after,
                    &field,
                    &tables,
                    &params,
                    None,
                    &mut optimized,
                )
                .unwrap();
                assert_eq!(reference_codes, actual_codes);
                assert_eq!(reference, optimized);
                assert_eq!(after.diff.len(), n);
            }
        }
    }

    #[test]
    fn nearest_errors_match_full_scan_at_zero_and_float_edges() {
        let reference = |tables: &Tables<'_>, id: usize, k: usize, v: V3| {
            let mut best = f32::MAX;
            let mut chosen = [0.0; 3];
            for &symbol in &tables.shortlist[id * k..id * k + k] {
                let p = tables.palette[usize::from(symbol)];
                let e = [v[0] - p[0], v[1] - p[1], v[2] - p[2]];
                let distance = (e[0] * e[0] + e[1] * e[1]) + e[2] * e[2];
                if distance < best {
                    best = distance;
                    chosen = e;
                }
            }
            chosen.map(f32::to_bits)
        };
        let mut rng = Rng(0x0E_A2357);
        for round in 0..64 {
            let mut palette: Vec<V3> = (0..16)
                .map(|_| std::array::from_fn(|_| rng.below(2049) as f32 * 0.125 - 64.0))
                .collect();
            if round % 2 == 0 {
                palette[0] = [-0.0, 0.0, -0.0];
                palette[1] = palette[0];
                palette[2] = [f32::from_bits(1), -f32::from_bits(1), 0.0];
                palette[3] = [f32::MAX, 0.0, 0.0];
                palette[4] = [f32::NAN, 0.0, 0.0];
            }
            for k in [0, 1, 3, 4, 7, 8, 15, 16] {
                let shortlist: Vec<u8> = (0..4)
                    .flat_map(|id| (0..k).map(move |n| ((n + id * 3) % 16) as u8))
                    .collect();
                let tables = Tables {
                    lab: &[[0.0; 3]; 4],
                    shortlist: &shortlist,
                    palette: &palette,
                };
                let scalar = Distances::default();
                let mut packed = Distances::default();
                packed.prepare(&shortlist, &palette, k, true);
                for id in 0..4 {
                    let first = palette[(id * 3) % 16];
                    for v in [
                        first,
                        first.map(|x| x + 0.03125),
                        [-0.0, -0.0, 0.0],
                        [f32::from_bits(1), 0.0, 0.0],
                        [f32::MIN_POSITIVE, 0.0, 0.0],
                        [f32::MAX, f32::MAX, 0.0],
                        [f32::INFINITY, 0.0, 0.0],
                        [f32::NAN, 0.0, 0.0],
                    ] {
                        let expected = reference(&tables, id, k, v);
                        for cache in [&scalar, &packed] {
                            assert_eq!(
                                nearest_error(&tables, cache, id, k, v).map(f32::to_bits),
                                expected,
                                "round={round} k={k} id={id} v={v:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn equal_distances_keep_the_first_shortlisted_error() {
        let palette = [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        for shortlist in [[0, 1, 2, 3], [1, 0, 3, 2], [3, 2, 0, 1]] {
            let tables = Tables {
                lab: &[[0.0; 3]],
                shortlist: &shortlist,
                palette: &palette,
            };
            let scalar = Distances::default();
            let mut packed = Distances::default();
            packed.prepare(&shortlist, &palette, 4, true);
            let reference = nearest_error(&tables, &scalar, 0, 4, [0.0; 3]);
            assert_eq!(reference, sub([0.0; 3], palette[usize::from(shortlist[0])]));
            assert_eq!(reference, nearest_error(&tables, &packed, 0, 4, [0.0; 3]));
        }
    }

    #[test]
    fn bounded_evaluation_keeps_winners_and_rejects_ties_at_float_boundaries() {
        let ids = [0; 8];
        let classes = [FREE; 8];
        let screen_error = [0.0, 0.5, 0.25, 2.0, 0.0, 1.0, 0.0, 0.125];
        let lab = [[0.25, 0.5, -0.25]];
        let palette = [[0.0; 3], [1.0, -0.25, 0.5]];
        let tables = Tables {
            lab: &lab,
            shortlist: &[0, 1],
            palette: &palette,
        };
        let distances = Distances::default();
        let symbols = [0, 1, 2, 0, 2, 1, 0, 1];
        let diff = [[0.125, -0.25, 0.5]; 8];
        for weight in [0.0, 1.0 / 255.0, 1.0] {
            let weights = [weight; 8];
            for width in [1, 3, 7] {
                let field = Field {
                    width,
                    ids: &ids,
                    class: &classes,
                    weight: &weights,
                    screen_error: &screen_error,
                };
                for lambda in [0.0, 0.0625, 1.0, 64.0] {
                    let cx = Ctx {
                        selected_error: false,
                        gain: 0.6,
                        n: ids.len(),
                        w: width as u32,
                        k: 2,
                        field: &field,
                        tables: &tables,
                        lambda,
                        carry_share: 0.2625,
                        t: 2,
                        free: &[],
                        distances: &distances,
                    };
                    let reference = evaluate::<false, true>(
                        &cx,
                        &diff,
                        &symbols,
                        0,
                        0,
                        [0.25; 3],
                        9.0,
                        f32::INFINITY,
                    )
                    .unwrap();
                    let cost = (9.0 + lambda * reference.0) / symbols.len() as f32;
                    for ceiling in [
                        0.0,
                        f32::from_bits(cost.to_bits() - 1),
                        cost,
                        f32::from_bits(cost.to_bits() + 1),
                        f32::INFINITY,
                    ] {
                        let result = evaluate::<true, true>(
                            &cx, &diff, &symbols, 0, 0, [0.25; 3], 9.0, ceiling,
                        );
                        assert_eq!(result, (cost < ceiling).then_some(reference));
                    }
                }
            }
        }
    }

    #[test]
    fn packed_and_scalar_colour_searches_emit_identical_codes() {
        let mut rng = Rng(85327);
        let mut scalar_scratch = Scratch::new();
        let mut packed_scratch = Scratch::new();
        for k in [4, 7, 8, 15, 16] {
            for exact in [false, true] {
                let width = 79;
                let n = width * 130;
                let mut s = setup(&mut rng, n, width, 63, k, 3);
                if exact {
                    for id in 1..s.lab.len() {
                        s.lab[id] = s.palette[usize::from(s.shortlist[id * k])];
                    }
                }
                let field = Field {
                    width,
                    ids: &s.ids,
                    class: &s.class,
                    weight: &s.weight,
                    screen_error: &s.screen_error,
                };
                let tables = Tables {
                    lab: &s.lab,
                    shortlist: &s.shortlist,
                    palette: &s.palette,
                };
                for eager_clear in [false, true] {
                    for (lambda, topk) in [
                        (0.0, 1),
                        (0.02, 1),
                        (0.02, 4),
                        (2.0, 1),
                        (2.0, 4),
                        (64.0, 1),
                    ] {
                        for budget in [0, k + 1, 16, 48, 64] {
                            let params = Params {
                                selected_error: false,
                                lambda,
                                gain: 0.6,
                                min_code_size: s.mcs,
                                t: s.t,
                                eager_clear,
                                search: Search::new(k, budget, topk),
                                free_bits: 0.5,
                            };
                            let mut reference = vec![0; n];
                            let mut optimized = vec![0; n];
                            let before = parse_frame_inner::<false, false>(
                                &mut scalar_scratch,
                                &field,
                                &tables,
                                &params,
                                None,
                                &mut reference,
                            )
                            .unwrap();
                            let after = parse_frame_inner::<true, true>(
                                &mut packed_scratch,
                                &field,
                                &tables,
                                &params,
                                None,
                                &mut optimized,
                            )
                            .unwrap();
                            assert_eq!(
                                before, after,
                                "k={k}, eager={eager_clear}, lambda={lambda}, budget={budget}"
                            );
                            assert_eq!(reference, optimized);
                            assert_decodes_to(&after, s.mcs, width, &optimized);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_same_input_gives_the_same_codes() {
        let mut rng = Rng(5);
        let width = 41;
        let s = setup(&mut rng, 41 * 240, width, 30, 8, 4);
        let a = run(&s, width, 0.7, Search::new(8, 48, 4), false);
        let b = run(&s, width, 0.7, Search::new(8, 48, 4), false);
        assert_eq!(a, b);
    }

    #[test]
    fn stop_is_polled_per_row() {
        struct After(std::sync::atomic::AtomicU32);
        impl Stop for After {
            fn should_stop(&self) -> bool {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 3
            }
        }
        let mut rng = Rng(1);
        let s = setup(&mut rng, 5000, 25, 10, 4, 3);
        let field = Field {
            width: 25,
            ids: &s.ids,
            class: &s.class,
            weight: &s.weight,
            screen_error: &s.screen_error,
        };
        let tables = Tables {
            lab: &s.lab,
            shortlist: &s.shortlist,
            palette: &s.palette,
        };
        let params = Params {
            selected_error: false,
            lambda: 1.0,
            gain: 0.6,
            min_code_size: s.mcs,
            t: s.t,
            eager_clear: false,
            search: Search::new(4, 16, 1),
            free_bits: 0.5,
        };
        let stop = After(Default::default());
        let mut indices = vec![0u8; 5000];
        let result = parse_frame(
            &mut Scratch::new(),
            &field,
            &tables,
            &params,
            Some(&stop),
            &mut indices,
        );
        assert!(result.is_err());
    }
}
