//! What the lossy layer learns about the source once per encode, and every probe then shares:
//! a book of the distinct colours (each with its perceptual coordinates), the colour of every
//! pixel as an id into it, a masking weight per pixel, and the facts the frame planner asks of
//! neighbouring frames (which pixels a disposal has to clear, which frames repeat).
//!
//! A colour book instead of a perceptual plane: a GIF's frames hold few distinct colours, so the
//! per-colour work (conversion, the palette's k nearest entries) is done once per colour, and a
//! pixel costs four bytes of id plus one of weight. The book holds at most [`MAX_COLOURS`]
//! entries (the posterised histogram of the design): past that, colours are merged by dropping
//! low bits of each channel until they fit, the merged colour being the first one seen.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;

use crate::animation::{Animation, Px};
use crate::percept::{self, Lab};
use crate::source::{Disposal, Rect, SourceStructure};
use crate::Effort;

/// Most distinct colours the book holds.
pub(crate) const MAX_COLOURS: usize = 1 << 20;

/// The masking weight is `C / (C + local variance)` with the variance on the x100 Oklab scale
/// squared: errors count more in flat regions (SSIM's sensitivity `1/(σ² + c)`) than where the
/// source itself varies. Stored in 1/255ths, never below [`MIN_WEIGHT`].
const MASKING_C: i64 = 4;
const MIN_WEIGHT: u8 = 16;
/// A change over this squared distance (sixteenths of the x100 Oklab scale, squared: 36 units
/// squared) counts as motion, and so does everything within [`MOTION_RADIUS`] pixels of it.
const MOTION_BIG: u32 = 36 * 256;
/// Changes smaller than this are not counted as activity in a noise-dominated animation.
/// The threshold is on the same fixed-point Oklab distance scale as `MOTION_BIG`.
pub(crate) const MOTION_MATERIAL: u32 = 8 * 256;
const MOTION_RADIUS: usize = 6;
/// The window (radius) in which the share of pixels that changed at all is counted, and the
/// share (percent) over which a neighbourhood is busy.
const BUSY_RADIUS: usize = 4;
/// Share (percent) of pixels changing per frame under which an animation is quiet.
const QUIET_PERCENT: u64 = 10;
const BUSY_SHARE_PERCENT: usize = 30;

/// A hasher for pixel words: one multiplication. Lookups only; no output depends on iteration
/// order.
#[derive(Default)]
struct WordHasher(u64);

impl Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.0 = u64::from(value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type WordMap<V> = HashMap<u32, V, BuildHasherDefault<WordHasher>>;

pub(crate) struct Analysis {
    pub width: usize,
    pub height: usize,
    /// Colour of each id; id 0 stands for a transparent pixel.
    pub rgb: Vec<[u8; 3]>,
    pub lab: Vec<Lab>,
    /// Pixels of each colour over the whole animation (id 0: transparent ones).
    pub counts: Vec<u64>,
    /// Per frame, the id of every canvas pixel.
    pub ids: Vec<Box<[u32]>>,
    /// Per frame, the masking weight of every canvas pixel in 1/255ths (0 for transparent).
    pub weight: Vec<Box<[u8]>>,
    /// Outside these spans, both source IDs and their weights match the first frame.
    pub weight_spans: Option<Vec<Range<usize>>>,
    pub dirty_tiles: Option<DirtyTiles>,
    /// Few pixels change from frame to frame (under [`QUIET_PERCENT`] of them on average): small
    /// changes are noise to be left alone, not the signal of a dithered picture.
    pub quiet: bool,
    /// Most pixels change exact colour, but fewer than 10% move by a material perceptual amount.
    /// This distinguishes screen-capture noise from genuinely moving photographic texture.
    pub noise_like: bool,
    /// Per frame, the pixels near a big change since the frame before (all false for frame 0).
    pub moving: Vec<Box<[bool]>>,
    /// Per frame `t`: the bounds of the pixels opaque in `t` and transparent in `t + 1`, which
    /// only a disposal can clear. None for the last frame and when nothing has to be cleared.
    pub clears: Vec<Option<Rect>>,
    /// Frame `t` shows the same picture as frame `t - 1`.
    pub identical: Vec<bool>,
    pub any_opaque: bool,
}

/// `f` over `0..count`, results in index order, across threads when the `parallel` feature is on.
pub(crate) fn map_indexed<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..count).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..count).map(f).collect()
    }
}

fn mask_for(shift: u32) -> u32 {
    let channel = (0xffu32 << shift) & 0xff;
    channel | channel << 8 | channel << 16 | 0xff00_0000
}

struct SparseChanges {
    count: u64,
    rows: Vec<Range<usize>>,
}

struct Book {
    changes: Option<SparseChanges>,
    rgb: Vec<[u8; 3]>,
    counts: Vec<u64>,
    ids: Vec<Box<[u32]>>,
}

struct BookBuilder {
    book: Book,
    ids_by_colour: WordMap<u32>,
    mask: u32,
    last: Option<(u32, u32)>,
}

impl BookBuilder {
    fn new(frames: usize, shift: u32) -> Self {
        Self {
            book: Book {
                changes: None,
                rgb: vec![[0, 0, 0]],
                counts: vec![0],
                ids: Vec::with_capacity(frames),
            },
            ids_by_colour: WordMap::default(),
            mask: mask_for(shift),
            last: None,
        }
    }

    #[inline]
    fn colour_id(&mut self, px: Px) -> Option<u32> {
        if px.is_transparent() {
            return Some(0);
        }
        let key = px.bits() & self.mask;
        if let Some((last, id)) = self.last {
            if last == key {
                return Some(id);
            }
        }
        let next = self.book.rgb.len() as u32;
        let id = *self.ids_by_colour.entry(key).or_insert(next);
        if id == next {
            if self.book.rgb.len() > MAX_COLOURS {
                return None;
            }
            self.book.rgb.push(px.to_rgb());
            self.book.counts.push(0);
        }
        self.last = Some((key, id));
        Some(id)
    }

    fn dense(mut self, source: &Animation) -> Option<Book> {
        for t in 0..source.frame_count() {
            let (pixels, _) = source.frame(t).expect("in range");
            let previous = t.checked_sub(1).and_then(|t| source.frame(t));
            let mut frame = vec![0u32; pixels.len()];
            for (p, &px) in pixels.iter().enumerate() {
                let id = if px.is_transparent() {
                    0
                } else if previous.is_some_and(|(before, _)| before[p] == px) {
                    self.book.ids[t - 1][p]
                } else {
                    self.colour_id(px)?
                };
                frame[p] = id;
                self.book.counts[id as usize] += 1;
            }
            self.book.ids.push(frame.into_boxed_slice());
        }
        Some(self.book)
    }

    fn sparse(mut self, source: &Animation, structure: &SourceStructure) -> Option<Book> {
        let frames = source.frame_count();
        let width = usize::from(source.canvas().0);
        let (first, _) = source.frame(0).expect("animation has a frame");
        let mut frame = Vec::with_capacity(first.len());
        for &px in first {
            let id = self.colour_id(px)?;
            frame.push(id);
            self.book.counts[id as usize] += frames as u64;
        }
        self.book.ids.push(frame.into_boxed_slice());

        // A pixel differs from the opening frame at some point iff it changes
        // on some transition. Record both facts while the previous ID is hot.
        let mut changes = SparseChanges {
            count: 0,
            rows: vec![width..0; first.len() / width],
        };
        // Count each assignment through the end of the timeline. A change
        // transfers just the remaining frames from the old ID to the new one.
        for t in 1..frames {
            let (before, _) = source.frame(t - 1).expect("in range");
            let (now, _) = source.frame(t).expect("in range");
            let mut frame = self.book.ids[t - 1].clone();
            let remaining = (frames - t) as u64;
            let region = changed_region(structure, t);
            for y in region.rows() {
                let row = y * width;
                let span = row + region.left()..row + region.right();
                let previous = &before[span.clone()];
                let current = &now[span.clone()];
                let ids = &mut frame[span];
                let range = &mut changes.rows[y];
                for (offset, ((&a, &b), id)) in previous.iter().zip(current).zip(ids).enumerate() {
                    if a == b {
                        continue;
                    }
                    let next = self.colour_id(b)?;
                    if next != *id {
                        let x = region.left() + offset;
                        changes.count += 1;
                        range.start = range.start.min(x);
                        range.end = range.end.max(x + 1);
                        self.book.counts[*id as usize] -= remaining;
                        self.book.counts[next as usize] += remaining;
                        *id = next;
                    }
                }
            }
            self.book.ids.push(frame);
        }
        self.book.changes = Some(changes);
        Some(self.book)
    }
}

/// Numbers every distinct colour (merged to `shift` dropped bits per channel), or None when
/// there would be more than [`MAX_COLOURS`].
fn build_book(source: &Animation, shift: u32) -> Option<Book> {
    let frames = source.frame_count();
    let (width, height) = source.canvas();
    let pixels = Rect::full(width, height).area() as u64;
    let builder = BookBuilder::new(frames, shift);
    let sparse = source.structure().filter(|structure| {
        frames > 1
            && pixels >= 8192
            && (1..frames)
                .map(|t| changed_region(structure, t).area() as u64)
                .sum::<u64>()
                * 2
                <= pixels * (frames - 1) as u64
    });
    if let Some(structure) = sparse {
        builder.sparse(source, structure)
    } else {
        builder.dense(source)
    }
}

/// One flag per tile and transition, shared across palette and lambda probes.
/// Compare the entire 3×3 masking footprint. An unchanged tile then has identical IDs
/// and weights even at tile boundaries. The planner separately tracks unsettled pixels.
pub(crate) struct DirtyTiles {
    columns: usize,
    per_frame: usize,
    changed: Vec<bool>,
}

impl DirtyTiles {
    pub const SIDE: usize = 16;

    fn new(ids: &[Box<[u32]>], width: usize, height: usize) -> Option<Self> {
        let columns = width.div_ceil(Self::SIDE);
        let per_frame = columns * height.div_ceil(Self::SIDE);
        let mut changed = Vec::with_capacity(per_frame * (ids.len() - 1));
        for pair in ids.windows(2) {
            for y in (0..height).step_by(Self::SIDE) {
                for x in (0..width).step_by(Self::SIDE) {
                    let left = x.saturating_sub(1);
                    let right = (x + Self::SIDE + 1).min(width);
                    let mut rows = y.saturating_sub(1)..(y + Self::SIDE + 1).min(height);
                    changed.push(rows.any(|row| {
                        let span = row * width + left..row * width + right;
                        pair[0][span.clone()] != pair[1][span]
                    }));
                }
            }
        }
        // Widespread low-amplitude noise can have few changed pixels but touch every tile.
        (changed.iter().filter(|&&v| v).count() * 2 < changed.len()).then_some(Self {
            columns,
            per_frame,
            changed,
        })
    }

    /// Join adjacent tiles into scanlines. Include every candidate from the previous
    /// coded frame, even if its pixel was ultimately left transparent by the parser.
    pub fn runs(
        &self,
        t: usize,
        y: usize,
        width: usize,
        pending: Option<Rect>,
        out: &mut Vec<Range<usize>>,
    ) {
        let start = (t - 1) * self.per_frame + y / Self::SIDE * self.columns;
        let band = &self.changed[start..start + self.columns];
        let pending = pending.filter(|r| r.top() < y + Self::SIDE && r.bottom() > y);
        out.clear();
        for (i, &dirty) in band.iter().enumerate() {
            let x = i * Self::SIDE;
            let end = (x + Self::SIDE).min(width);
            if dirty || pending.is_some_and(|r| r.left() < end && r.right() > x) {
                if let Some(last) = out.last_mut().filter(|r| r.end == x) {
                    last.end = end;
                } else {
                    out.push(x..end);
                }
            }
        }
    }
}

/// Columns whose 3×3 masking neighbourhood can differ from the first frame.
fn weight_update_spans(ids: &[Box<[u32]>], width: usize, height: usize) -> Vec<Range<usize>> {
    let rows = (0..height).map(|y| {
        let range = y * width..(y + 1) * width;
        let reference = &ids[0][range.clone()];
        let (mut start, mut end) = (width, 0);
        for frame in &ids[1..] {
            let row = &frame[range.clone()];
            if reference[..start] != row[..start] {
                start = reference[..start]
                    .iter()
                    .zip(&row[..start])
                    .position(|(a, b)| a != b)
                    .expect("different prefixes");
                end = end.max(start + 1);
            }
            if start != width && reference[end..] != row[end..] {
                end += reference[end..]
                    .iter()
                    .zip(&row[end..])
                    .rposition(|(a, b)| a != b)
                    .expect("different suffixes")
                    + 1;
            }
            if start == 0 && end == width {
                break;
            }
        }
        start..end
    });
    expand_rows(rows, width, height)
}

fn expand_rows(
    rows: impl IntoIterator<Item = Range<usize>>,
    width: usize,
    height: usize,
) -> Vec<Range<usize>> {
    let mut expanded = vec![width..0; height];
    for (y, Range { start, end }) in rows.into_iter().enumerate() {
        if end != 0 {
            for span in &mut expanded[y.saturating_sub(1)..=(y + 1).min(height - 1)] {
                span.start = span.start.min(start.saturating_sub(1));
                span.end = span.end.max((end + 1).min(width));
            }
        }
    }
    for span in &mut expanded {
        if span.start >= span.end {
            *span = 0..0;
        }
    }
    expanded
}

/// The weights of one frame: how much an error at each pixel counts.
fn masking_weights(
    ids: &[u32],
    lab: &[Lab],
    width: usize,
    height: usize,
    reuse: Option<(&[u8], &[Range<usize>])>,
) -> Box<[u8]> {
    let mut weight = reuse.map_or_else(|| vec![0; ids.len()], |(first, _)| first.to_vec());
    let c256 = MASKING_C * 256;
    for y in 0..height {
        let (top, bottom) = (y.saturating_sub(1), (y + 1).min(height - 1));
        let columns = reuse.map_or(0..width, |(_, spans)| spans[y].clone());
        for x in columns {
            let centre = ids[y * width + x];
            if centre == 0 {
                weight[y * width + x] = 0;
                continue;
            }
            let (left, right) = (x.saturating_sub(1), (x + 1).min(width - 1));
            let (mut n, mut sum, mut sum2) = (0i64, [0i64; 3], [0i64; 3]);
            let mut flat = true;
            for yy in top..=bottom {
                for xx in left..=right {
                    let id = ids[yy * width + xx];
                    if id == 0 {
                        continue;
                    }
                    flat &= id == centre;
                    let l = lab[id as usize];
                    n += 1;
                    for c in 0..3 {
                        let v = i64::from(l[c]);
                        sum[c] += v;
                        sum2[c] += v * v;
                    }
                }
            }
            weight[y * width + x] = if flat {
                255
            } else {
                // Variance per channel in sixteenths squared: (n * sum2 - sum^2) / n^2.
                let var16: i64 = (0..3)
                    .map(|c| (n * sum2[c] - sum[c] * sum[c]) / (n * n))
                    .sum();
                ((255 * c256 / (c256 + var16)) as u8).max(MIN_WEIGHT)
            };
        }
    }
    weight.into_boxed_slice()
}

fn frame_weights(
    ids: &[Box<[u32]>],
    lab: &[Lab],
    width: usize,
    height: usize,
    spans: Option<&[Range<usize>]>,
) -> Vec<Box<[u8]>> {
    if let Some(spans) = spans {
        let first = masking_weights(&ids[0], lab, width, height, None);
        let rest = map_indexed(ids.len() - 1, |t| {
            masking_weights(&ids[t + 1], lab, width, height, Some((&first, spans)))
        });
        let mut weights = Vec::with_capacity(ids.len());
        weights.push(first);
        weights.extend(rest);
        return weights;
    }
    map_indexed(ids.len(), |t| {
        masking_weights(&ids[t], lab, width, height, None)
    })
}

/// Sums of `plane` over the window of radius `r` around every pixel.
fn window_sums(plane: &[u16], width: usize, height: usize, r: usize) -> Vec<u16> {
    let mut rows = vec![0u16; width * height];
    for y in 0..height {
        let line = &plane[y * width..(y + 1) * width];
        let mut sum: u16 = line[..=r.min(width - 1)].iter().sum();
        for x in 0..width {
            rows[y * width + x] = sum;
            if x + r + 1 < width {
                sum += line[x + r + 1];
            }
            if x >= r {
                sum -= line[x - r];
            }
        }
    }
    let mut out = vec![0u16; width * height];
    for x in 0..width {
        let mut sum: u16 = (0..=r.min(height - 1)).map(|y| rows[y * width + x]).sum();
        for y in 0..height {
            out[y * width + x] = sum;
            if y + r + 1 < height {
                sum += rows[(y + r + 1) * width + x];
            }
            if y >= r {
                sum -= rows[(y - r) * width + x];
            }
        }
    }
    out
}

/// Outside the new drawing and the old disposal, the decoder left the screen alone.
fn changed_region(structure: &SourceStructure, frame: usize) -> Rect {
    let previous = &structure.frames[frame - 1];
    let changed = structure.frames[frame].rect;
    if previous.disposal == Disposal::Keep {
        changed
    } else {
        changed.union(previous.rect)
    }
}

fn motion_region(source: &Animation, frame: usize, canvas: Rect) -> Rect {
    let Some(structure) = source.structure() else {
        return canvas;
    };
    expanded_region(structure, frame, canvas, MOTION_RADIUS.max(BUSY_RADIUS))
}

/// Include the previous disposal and neighbours affected by the local filter.
pub(crate) fn expanded_region(
    structure: &SourceStructure,
    frame: usize,
    canvas: Rect,
    radius: usize,
) -> Rect {
    let changed = changed_region(structure, frame);
    let left = changed.left().saturating_sub(radius);
    let top = changed.top().saturating_sub(radius);
    let right = (changed.right() + radius).min(canvas.right());
    let bottom = (changed.bottom() + radius).min(canvas.bottom());
    let region = Rect {
        x: left as u16,
        y: top as u16,
        w: (right - left) as u16,
        h: (bottom - top) as u16,
    };
    if region.area() <= canvas.area() / 2 {
        region
    } else {
        canvas
    }
}

/// Marks the pixels where a small change is not noise: within [`MOTION_RADIUS`] of a pixel that
/// changed by more than [`MOTION_BIG`] since the frame before (or went to or from transparent),
/// or in a neighbourhood where more than [`BUSY_SHARE_PERCENT`]% of the pixels changed at all (a dithered
/// picture changes everywhere, and there a changed pixel costs a pixel of a run, where an
/// isolated one breaks a run of unchanged pixels).
fn motion_plane(
    before: &[u32],
    now: &[u32],
    lab: &[Lab],
    canvas_width: usize,
    region: Rect,
) -> Box<[bool]> {
    let (width, height) = (usize::from(region.w), usize::from(region.h));
    let mut big = vec![0u16; region.area()];
    let mut any = vec![0u16; region.area()];
    for (line, y) in region.rows().enumerate() {
        let row = y * canvas_width;
        let start = row + region.left();
        let end = row + region.right();
        for (x, (&a, &b)) in before[start..end].iter().zip(&now[start..end]).enumerate() {
            let (a, b) = (a as usize, b as usize);
            if a != b {
                let at = line * width + x;
                any[at] = 1;
                if a == 0 || b == 0 || percept::distance2(lab[a], lab[b]) > MOTION_BIG {
                    big[at] = 1;
                }
            }
        }
    }
    let near_big = window_sums(&big, width, height, MOTION_RADIUS);
    let busy = window_sums(&any, width, height, BUSY_RADIUS);
    let window = (2 * BUSY_RADIUS + 1) * (2 * BUSY_RADIUS + 1);
    let limit = (window * BUSY_SHARE_PERCENT / 100) as u16;
    let mut moving = near_big
        .iter()
        .zip(&busy)
        .map(|(&b, &a)| b > 0 || a > limit);
    if region.area() == before.len() {
        return moving.collect();
    }

    let mut full = vec![false; before.len()];
    for y in region.rows() {
        let row = y * canvas_width;
        let dest = &mut full[row + region.left()..row + region.right()];
        for (value, flag) in dest.iter_mut().zip(&mut moving) {
            *value = flag;
        }
    }
    full.into_boxed_slice()
}

fn bounds_of(rows: impl Iterator<Item = (usize, usize, usize)>) -> Option<Rect> {
    let mut found: Option<(usize, usize, usize, usize)> = None;
    for (y, first, last) in rows {
        found = Some(match found {
            None => (first, y, last, y),
            Some((l, t, r, b)) => (l.min(first), t.min(y), r.max(last), b.max(y)),
        });
    }
    found.map(|(l, t, r, b)| Rect {
        x: l as u16,
        y: t as u16,
        w: (r + 1 - l) as u16,
        h: (b + 1 - t) as u16,
    })
}

/// Bounds of the pixels opaque in `now` and transparent in `next`.
fn clear_bounds(now: &[Px], next: &[Px], width: usize) -> Option<Rect> {
    bounds_of(
        now.chunks_exact(width)
            .zip(next.chunks_exact(width))
            .enumerate()
            .filter_map(|(y, (a, b))| {
                let clears = |(&p, &q): (&Px, &Px)| !p.is_transparent() && q.is_transparent();
                let mut pairs = a.iter().zip(b);
                let first = pairs.clone().position(clears)?;
                let last = pairs.rposition(clears).unwrap_or(first);
                Some((y, first, last))
            }),
    )
}

impl Analysis {
    #[cfg(test)]
    pub(crate) fn new(source: &Animation) -> Analysis {
        Self::for_effort(source, Effort::Normal)
    }

    pub(crate) fn for_effort(source: &Animation, effort: Effort) -> Analysis {
        let (w, h) = source.canvas();
        let (width, height) = (usize::from(w), usize::from(h));
        let frames = source.frame_count();

        let mut shift = 0;
        let book = loop {
            if let Some(book) = build_book(source, shift) {
                break book;
            }
            shift += 1;
            assert!(shift < 8, "one colour per channel value always fits");
        };
        let Book {
            rgb,
            counts,
            ids,
            changes,
        } = book;
        let lab: Vec<Lab> = rgb.iter().map(|&c| percept::lab_of_rgb(c)).collect();

        let mut clears = Vec::with_capacity(frames);
        let mut identical = Vec::with_capacity(frames);
        for t in 0..frames {
            let (now, _) = source.frame(t).expect("in range");
            // ID zero counts every transparent pixel, including held frames.
            // The loop boundary is supplied separately below.
            clears.push(if counts[0] == 0 {
                None
            } else {
                source
                    .frame(t + 1)
                    .and_then(|(next, _)| clear_bounds(now, next, width))
            });
            identical.push(t > 0 && source.frame(t - 1).is_some_and(|(before, _)| before == now));
        }
        if let Some(cycle) = source.cycle() {
            clears[frames - 1] = cycle.clear;
        }
        let any_opaque = counts.iter().skip(1).any(|&c| c > 0);
        let changed: u64 = changes.as_ref().map_or_else(
            || {
                (1..frames)
                    .map(|t| {
                        ids[t - 1]
                            .iter()
                            .zip(ids[t].iter())
                            .filter(|(a, b)| a != b)
                            .count() as u64
                    })
                    .sum()
            },
            |edits| edits.count,
        );
        let total = (width * height * frames.saturating_sub(1)) as u64;
        let quiet = changed * 100 <= total * QUIET_PERCENT;
        let weight_spans = (quiet && total >= 1_000_000)
            .then(|| match changes {
                Some(edits) => expand_rows(edits.rows, width, height),
                None => weight_update_spans(&ids, width, height),
            })
            .filter(|spans| spans.iter().map(Range::len).sum::<usize>() * 4 <= width * height * 3);
        let weight = frame_weights(&ids, &lab, width, height, weight_spans.as_deref());
        // Fast has fewer probes to amortize a second scan of all frame pairs.
        // Its existing row spans already skip at least 75% of the canvas here.
        let compact_spans = effort == Effort::Fast
            && weight_spans.as_ref().is_some_and(|spans| {
                spans.iter().map(Range::len).sum::<usize>() <= width * height / 4
            });
        let dirty_tiles = (!compact_spans
            && quiet
            && total >= 1_000_000
            && width >= 32
            && height >= 32
            && counts[0] == 0
            && clears.iter().all(Option::is_none))
        .then(|| DirtyTiles::new(&ids, width, height))
        .flatten();
        let noise_like = !quiet && {
            let material: u64 = (1..frames)
                .map(|t| {
                    ids[t - 1]
                        .iter()
                        .zip(ids[t].iter())
                        .filter(|(a, b)| {
                            let (a, b) = (**a as usize, **b as usize);
                            a != b
                                && (a == 0
                                    || b == 0
                                    || percept::distance2(lab[a], lab[b]) > MOTION_MATERIAL)
                        })
                        .count() as u64
                })
                .sum();
            material * 100 <= total * QUIET_PERCENT
        };
        let canvas = Rect::full(w, h);
        let moving = map_indexed(frames, |t| {
            if t == 0 || identical[t] {
                vec![false; width * height].into_boxed_slice()
            } else {
                motion_plane(
                    &ids[t - 1],
                    &ids[t],
                    &lab,
                    width,
                    motion_region(source, t, canvas),
                )
            }
        });
        Analysis {
            width,
            height,
            rgb,
            lab,
            counts,
            ids,
            weight,
            weight_spans,
            dirty_tiles,
            quiet,
            noise_like,
            moving,
            clears,
            identical,
            any_opaque,
        }
    }

    pub(crate) fn frames(&self) -> usize {
        self.ids.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::PlayedDelay;

    fn animation(frames: &[&[Px]], width: u16) -> Animation {
        let height = (frames[0].len() / usize::from(width)) as u16;
        let mut builder = Animation::builder(width, height);
        for f in frames {
            builder
                .push_pixels(f.to_vec(), PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        builder.finish().unwrap()
    }

    const A: Px = Px::opaque(10, 20, 30);
    const B: Px = Px::opaque(200, 100, 50);
    const T: Px = Px::TRANSPARENT;

    #[test]
    fn book_ids_counts_and_neighbour_facts() {
        let f0 = [A, A, B, T];
        let f1 = [A, A, B, T];
        let f2 = [T, A, B, B];
        let analysis = Analysis::new(&animation(&[&f0, &f1, &f2], 2));
        assert_eq!(analysis.rgb.len(), 3);
        assert_eq!(analysis.ids[0].as_ref(), &[1, 1, 2, 0]);
        assert_eq!(analysis.ids[2].as_ref(), &[0, 1, 2, 2]);
        assert_eq!(analysis.counts, vec![3, 5, 4]);
        assert_eq!(analysis.identical, vec![false, true, false]);
        // Frame 1 to 2: pixel 0 is opaque then transparent.
        assert_eq!(
            analysis.clears[1],
            Some(Rect {
                x: 0,
                y: 0,
                w: 1,
                h: 1
            })
        );
        assert_eq!(analysis.clears[0], None);
        assert_eq!(analysis.clears[2], None);
        assert!(analysis.counts[0] > 0 && analysis.any_opaque);
    }

    #[test]
    fn opaque_white_at_the_start_is_not_the_transparent_colour_id() {
        let white = Px::opaque(255, 255, 255);
        let black = Px::opaque(0, 0, 0);
        let source = animation(&[&[white, white, black, white]], 2);
        let analysis = Analysis::new(&source);
        assert_eq!(analysis.ids[0].as_ref(), &[1, 1, 2, 1]);
        assert_eq!(analysis.rgb[1], [255, 255, 255]);
        assert_eq!(analysis.counts[0], 0);
        assert_eq!(analysis.counts[1], 3);
    }

    #[test]
    fn flat_regions_weigh_more_than_edges() {
        let mut pixels = vec![A; 36];
        for y in 0..6 {
            for x in 3..6 {
                pixels[y * 6 + x] = Px::opaque(250, 250, 250);
            }
        }
        let analysis = Analysis::new(&animation(&[&pixels], 6));
        let weight = &analysis.weight[0];
        assert_eq!(weight[0], 255);
        assert!(weight[2] < 128 && weight[2] >= MIN_WEIGHT);
        assert!(weight[3] < 128);
        assert_eq!(weight[5], 255);
    }

    #[test]
    fn fast_keeps_tiles_when_sparse_edits_span_many_columns() {
        let (width, height) = (512, 256);
        let first = vec![A; width * height];
        let mut next = first.clone();
        for y in 0..height / 2 {
            next[y * width] = B;
            next[y * width + width - 1] = B;
        }
        let source = animation(
            &[
                &first, &next, &first, &next, &first, &next, &first, &next, &first,
            ],
            width as u16,
        );
        let fast = Analysis::for_effort(&source, Effort::Fast);
        assert!(fast.weight_spans.is_some());
        assert!(fast.dirty_tiles.is_some());
    }

    #[test]
    fn dirty_tiles_include_weight_neighbours_and_partial_edges() {
        let (w, h) = (97, 49);
        let first = vec![1; w * h];
        let mut second = first.clone();
        second[16 * w + 15] = 2;
        second[w * h - 1] = 3;
        let ids = [first, second].map(Vec::into_boxed_slice);
        let tiles = DirtyTiles::new(&ids, w, h).unwrap();
        let mut runs = Vec::new();
        tiles.runs(1, 0, w, None, &mut runs);
        assert_eq!(runs, [0..32]);
        tiles.runs(
            1,
            16,
            w,
            Some(Rect {
                x: 60,
                y: 19,
                w: 5,
                h: 1,
            }),
            &mut runs,
        );
        assert_eq!(runs, [0..32, 48..80]);
        tiles.runs(1, 48, w, None, &mut runs);
        assert_eq!(runs, [80..97]);
        let dense = [vec![1; w * h], vec![2; w * h]].map(Vec::into_boxed_slice);
        assert!(DirtyTiles::new(&dense, w, h).is_none());
    }

    #[test]
    fn reused_weights_match_full_masks_at_edges_and_alpha_changes() {
        let (width, height) = (13, 11);
        let first: Vec<_> = (0..width * height)
            .map(|p| if p % 7 == 0 { 0 } else { 1 + (p % 2) as u32 })
            .collect();
        let mut second = first.clone();
        second[0] = 2;
        second[width * height - 1] = 0;
        let mut third = second.clone();
        third[5 * width + 6] = 0;
        let ids = [first, second, third].map(Vec::into_boxed_slice);
        let lab = [
            [0, 0, 0],
            percept::lab_of_rgb(A.to_rgb()),
            percept::lab_of_rgb(B.to_rgb()),
        ];
        let spans = weight_update_spans(&ids, width, height);
        assert_eq!(
            frame_weights(&ids, &lab, width, height, Some(&spans)),
            frame_weights(&ids, &lab, width, height, None),
        );
    }

    #[test]
    fn motion_marks_the_neighbourhood_of_big_changes() {
        let f0 = [A; 16];
        let mut f1 = [A; 16];
        f1[0] = B;
        let analysis = Analysis::new(&animation(&[&f0, &f1, &f1], 16));
        // Frame 1: pixel 0 changed by a lot; pixels within the radius are moving, the far ones
        // and frames 0 and 2 are not.
        assert!(analysis.moving[1][0] && analysis.moving[1][MOTION_RADIUS]);
        assert!(!analysis.moving[1][MOTION_RADIUS + 1] && !analysis.moving[1][15]);
        assert!(analysis.moving[0].iter().all(|&m| !m));
        assert!(analysis.moving[2].iter().all(|&m| !m));
    }

    #[test]
    fn decoded_sparse_analysis_matches_dense_across_disposals() {
        let (width, height) = (112, 80);
        let mut bytes = Vec::new();
        {
            let palette = [10, 20, 30, 200, 100, 50, 12, 20, 30];
            let mut encoder = gif::Encoder::new(&mut bytes, width, height, &palette).unwrap();
            for (left, top, w, h, index, dispose) in [
                (0, 0, width, height, 0, gif::DisposalMethod::Keep),
                (0, 0, 8, 8, 1, gif::DisposalMethod::Previous),
                (26, 10, 14, 14, 2, gif::DisposalMethod::Background),
                (16, 12, 6, 6, 1, gif::DisposalMethod::Keep),
                (110, 78, 2, 2, 1, gif::DisposalMethod::Keep),
            ] {
                encoder
                    .write_frame(&gif::Frame {
                        width: w,
                        height: h,
                        left,
                        top,
                        delay: 5,
                        dispose,
                        buffer: std::borrow::Cow::Owned(vec![
                            index;
                            usize::from(w) * usize::from(h)
                        ]),
                        ..gif::Frame::default()
                    })
                    .unwrap();
            }
        }
        let source = Animation::decode(&bytes, crate::DecodeLimits::default()).unwrap();
        for shift in [0, 2, 7] {
            let dense = BookBuilder::new(source.frame_count(), shift)
                .dense(&source)
                .unwrap();
            let sparse = BookBuilder::new(source.frame_count(), shift)
                .sparse(&source, source.structure().unwrap())
                .unwrap();
            assert_eq!(sparse.rgb, dense.rgb);
            assert_eq!(sparse.counts, dense.counts);
            assert_eq!(sparse.ids, dense.ids);
            let changes = sparse.changes.unwrap();
            let (w, h) = (usize::from(width), usize::from(height));
            assert_eq!(
                expand_rows(changes.rows, w, h),
                weight_update_spans(&dense.ids, w, h)
            );
            let changed: u64 = dense
                .ids
                .windows(2)
                .map(|pair| {
                    pair[0]
                        .iter()
                        .zip(pair[1].iter())
                        .filter(|(a, b)| a != b)
                        .count() as u64
                })
                .sum();
            assert_eq!(changes.count, changed);
        }
        let analysis = Analysis::new(&source);
        let canvas = Rect::full(width, height);
        for t in 1..source.frame_count() {
            assert_ne!(motion_region(&source, t, canvas), canvas);
            assert_eq!(
                analysis.moving[t],
                motion_plane(
                    &analysis.ids[t - 1],
                    &analysis.ids[t],
                    &analysis.lab,
                    usize::from(width),
                    canvas,
                ),
                "frame {t}"
            );
        }
        assert!(
            analysis.moving[2][0],
            "restore to previous changed the old rectangle"
        );
        assert!(
            analysis.moving[3][10 * usize::from(width) + 26],
            "background disposal changed the old rectangle"
        );
    }

    #[test]
    fn low_amplitude_changes_identify_a_noise_like_animation() {
        let width = 32;
        let first = vec![Px::opaque(28, 30, 40); width * 16];
        let mut next = vec![Px::opaque(31, 33, 43); width * 16];
        next[0] = B;
        let analysis = Analysis::new(&animation(&[&first, &next], width as u16));
        assert!(!analysis.quiet);
        assert!(analysis.noise_like);
        assert!(analysis.moving[1][0]);

        let moving = vec![B; width * 16];
        let photographic = Analysis::new(&animation(&[&first, &moving], width as u16));
        assert!(!photographic.noise_like);
        assert!(photographic.moving[1].iter().all(|&m| m));
    }

    #[test]
    fn too_many_colours_are_merged_by_posterising() {
        // More colours than the cap cannot be built in a unit test cheaply; check the mask
        // function that does the merging instead.
        assert_eq!(mask_for(0), 0xffff_ffff);
        assert_eq!(mask_for(2), 0xfffc_fcfc);
        assert_eq!(mask_for(7), 0xff80_8080);
    }
}
