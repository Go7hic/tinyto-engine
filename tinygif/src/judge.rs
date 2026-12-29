//! The built-in judge (feature `judge`): SSIMULACRA2 on frames sampled across the playback,
//! with structural floors.
//!
//! The judge decodes the candidate bytes itself (`gif` 0.14 and a compositor), takes the moments
//! at the midpoints of equal spans of the played timeline (8 of them, fewer for large pictures
//! as in Tinyto's ruler: 600,000 pixels share the eight), scores each against the source frame
//! shown at that moment (a transparent pixel is drawn over black and over white, and the lower
//! score counts), and reports the mean and the lowest score. Before any scoring, every frame of
//! the output is held against the source frame it plays with: the transparency mask must be the
//! source's (`FloorFailure::Structure`), the PSNR at least 20 dB, SSIM at least 0.80 and the
//! worst 8x8 window at least 16 dB; a failure is a `Verdict::Fail`, not a score.
//!
//! Repeating sources that expose transparency are also assessed in their steady second
//! iteration. Each iteration must meet the target; returned mean/worst bound both.
//! Scores are evaluated online, retaining no sampled-canvas book or second animation.
//!
//! The worst frame may fall `WORST_ALLOWANCE` under the target while the mean reaches it.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use crate::animation::{Animation, PlayedDelay, Px};
use crate::ruler::{Bitmap, Ssimulacra2Reference};
use crate::screen::Screen;
use crate::source::Rect;
use crate::{FloorFailure, Judge, JudgeError, Verdict};

/// How far under the target the lowest sampled frame may fall while the mean reaches it.
pub const WORST_ALLOWANCE: f64 = 10.0;
const SAMPLES: usize = 8;
const FULL_SAMPLE_PIXELS: usize = 600_000;
const MIN_PSNR_DB: f64 = 20.0;
const MIN_BLOCK_DB: f64 = 16.0;
const BLOCK: usize = 8;
pub(crate) const SOURCE_CACHE_BYTES: u64 = 64 << 20;
pub(crate) const FLOOR_CACHE_BYTES: u64 = 8 << 20;
const FLOOR_CACHE_ENTRIES: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
struct FloorKey {
    index: usize,
    width: usize,
    height: usize,
    fingerprint: [u64; 2],
}

impl FloorKey {
    fn new(index: usize, width: usize, height: usize, shown: &[Px]) -> Self {
        Self {
            index,
            width,
            height,
            // A miss should not scan the canvas before running its floors.
            // This bounded tag only filters entries; find() proves equality
            // against every stored pixel, including pixels absent from the tag.
            fingerprint: crate::plan::hash_pixels(
                shown
                    .iter()
                    .step_by((shown.len() / 32).max(1))
                    .take(32)
                    .chain(shown.last())
                    .map(|pixel| pixel.bits()),
            ),
        }
    }
}

struct FloorEntry {
    key: FloorKey,
    shown: Box<[Px]>,
    failure: Option<FloorFailure>,
}

struct FloorCache {
    entries: [Option<FloorEntry>; FLOOR_CACHE_ENTRIES],
    head: usize,
    len: usize,
    bytes: u64,
    payload_limit: u64,
    #[cfg(test)]
    hits: usize,
    #[cfg(test)]
    misses: usize,
}

impl Default for FloorCache {
    fn default() -> Self {
        Self {
            entries: std::array::from_fn(|_| None),
            head: 0,
            len: 0,
            bytes: 0,
            payload_limit: FLOOR_CACHE_BYTES
                .saturating_sub(std::mem::size_of::<Mutex<Self>>() as u64),
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }
}

impl FloorCache {
    fn find(&mut self, key: FloorKey, shown: &[Px]) -> Option<Option<FloorFailure>> {
        let found = self
            .entries
            .iter()
            .flatten()
            .find(|entry| entry.key == key && entry.shown.as_ref() == shown)
            .map(|entry| entry.failure);
        #[cfg(test)]
        if found.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        found
    }

    fn retain(&mut self, key: FloorKey, shown: &[Px], failure: Option<FloorFailure>) {
        let Some(bytes) = shown
            .len()
            .checked_mul(std::mem::size_of::<Px>())
            .and_then(|bytes| u64::try_from(bytes).ok())
        else {
            return;
        };
        if bytes > self.payload_limit
            || self
                .entries
                .iter()
                .flatten()
                .any(|entry| entry.key == key && entry.shown.as_ref() == shown)
        {
            return;
        }
        while self.len == FLOOR_CACHE_ENTRIES || bytes > self.payload_limit - self.bytes {
            let old = self.entries[self.head].take().expect("occupied FIFO head");
            self.bytes -= (old.shown.len() * std::mem::size_of::<Px>()) as u64;
            self.head = (self.head + 1) % FLOOR_CACHE_ENTRIES;
            self.len -= 1;
            // Free the old plane before allocating its replacement.
            drop(old);
        }
        let slot = (self.head + self.len) % FLOOR_CACHE_ENTRIES;
        self.entries[slot] = Some(FloorEntry {
            key,
            shown: shown.into(),
            failure,
        });
        self.bytes += bytes;
        self.len += 1;
    }
}

struct SourcePicture {
    black: Ssimulacra2Reference,
    white: Option<Ssimulacra2Reference>,
    width: usize,
    height: usize,
}

impl SourcePicture {
    fn new(source: &[Px], width: usize, height: usize) -> Result<Self, JudgeError> {
        if width < 8 || height < 8 || width.checked_mul(height) != Some(source.len()) {
            return Err(JudgeError(
                "SSIMULACRA2 needs matching pictures of at least 8x8".into(),
            ));
        }
        let make = |background| {
            let rgb = rgb_for_score(source, background);
            Ssimulacra2Reference::of(Bitmap::packed(&rgb, width, height))
        };
        Ok(Self {
            black: make(0),
            white: source.iter().any(|p| p.is_transparent()).then(|| make(255)),
            width,
            height,
        })
    }

    fn compare(&self, shown: &[Px]) -> Result<f64, JudgeError> {
        if shown.len() != self.width * self.height {
            return Err(JudgeError("SSIMULACRA2 picture size differs".into()));
        }
        let compare = |reference: &Ssimulacra2Reference, background| {
            let rgb = rgb_for_score(shown, background);
            reference.compare_bitmap(Bitmap::packed(&rgb, self.width, self.height))
        };
        let mut lowest = compare(&self.black, 0);
        if let Some(white) = &self.white {
            lowest = lowest.min(compare(white, 255));
        }
        Ok(lowest)
    }

    fn retained_bytes(&self) -> u64 {
        std::mem::size_of::<Self>() as u64
            + 2 * std::mem::size_of::<usize>() as u64
            + self.black.retained_bytes()
            + self
                .white
                .as_ref()
                .map_or(0, Ssimulacra2Reference::retained_bytes)
    }
}

#[derive(Default)]
struct SourceCache {
    entries: Vec<(usize, Arc<SourcePicture>)>,
    bytes: u64,
}

impl SourceCache {
    fn find(&self, index: usize) -> Option<Arc<SourcePicture>> {
        self.entries
            .iter()
            .find(|(at, _)| *at == index)
            .map(|(_, picture)| Arc::clone(picture))
    }

    fn retain(
        &mut self,
        index: usize,
        picture: Arc<SourcePicture>,
        limit: u64,
    ) -> Arc<SourcePicture> {
        if let Some(found) = self.find(index) {
            return found;
        }
        let bytes = picture.retained_bytes();
        if self.entries.len() < SAMPLES && bytes <= limit.saturating_sub(self.bytes) {
            self.entries.push((index, Arc::clone(&picture)));
            self.bytes += bytes;
        }
        picture
    }
}

pub struct Ssimulacra2Judge<'a> {
    source: &'a Animation,
    target: f64,
    samples: usize,
    /// Start of each source frame in played centiseconds, and the total.
    starts: Vec<u64>,
    total: u64,
    source_cache: Mutex<SourceCache>,
    floor_cache: Option<Box<Mutex<FloorCache>>>,
}

impl<'a> Ssimulacra2Judge<'a> {
    /// A judge of outputs against `source`, passing at `target` on the mean of the sampled
    /// frames. Fails for a canvas under 8x8 pixels, which SSIMULACRA2 cannot score.
    pub fn new(source: &'a Animation, target: f64) -> Result<Self, JudgeError> {
        let (w, h) = source.canvas();
        if w < 8 || h < 8 {
            return Err(JudgeError(
                "SSIMULACRA2 needs a canvas of at least 8x8".into(),
            ));
        }
        let pixels = usize::from(w) * usize::from(h);
        let samples = (SAMPLES * FULL_SAMPLE_PIXELS / pixels.max(1)).clamp(2, SAMPLES);
        let mut starts = Vec::with_capacity(source.frame_count());
        let mut total = 0u64;
        for k in 0..source.frame_count() {
            starts.push(total);
            total += u64::from(source.frame(k).expect("in range").1.centiseconds());
        }
        Ok(Ssimulacra2Judge {
            source,
            target,
            samples,
            starts,
            total,
            source_cache: Mutex::new(SourceCache::default()),
            floor_cache: None,
        })
    }

    /// Opt in to an 8 MiB memo of structural floor results. Disabled by default:
    /// ordinary searches can be slower when candidate pictures rarely repeat.
    /// Hits require exact pixels; a busy cache is bypassed rather than waited on.
    /// Changing this setting clears any previously retained floor entries.
    pub fn with_floor_cache(mut self, enabled: bool) -> Self {
        self.floor_cache = enabled.then(|| Box::new(Mutex::new(FloorCache::default())));
        self
    }

    fn floor_frame(
        &self,
        index: usize,
        source: &[Px],
        shown: &[Px],
        width: usize,
        height: usize,
        errors: &mut Vec<u32>,
    ) -> Option<FloorFailure> {
        let Some(cache) = &self.floor_cache else {
            return floor_failure(source, shown, width, height, errors);
        };
        // Steady replay may change the source pixels at the same index.
        if !self
            .source
            .frame(index)
            .is_some_and(|(pixels, _)| std::ptr::eq(pixels, source))
        {
            return floor_failure(source, shown, width, height, errors);
        }
        let key = FloorKey::new(index, width, height, shown);
        let found = cache
            .try_lock()
            .ok()
            .and_then(|mut cache| cache.find(key, shown));
        if let Some(failure) = found {
            return failure;
        }
        // The cache is optional. Never make a probe wait for another probe
        // to compare or copy a canvas; a contended lookup or insertion is skipped.
        let failure = floor_failure(source, shown, width, height, errors);
        if let Ok(mut cache) = cache.try_lock() {
            cache.retain(key, shown, failure);
        }
        failure
    }

    fn score_frame(
        &self,
        index: usize,
        source: &[Px],
        shown: &[Px],
        width: usize,
        height: usize,
    ) -> Result<f64, JudgeError> {
        // A replayed steady reference can carry different colours at the same frame index.
        let original = self
            .source
            .frame(index)
            .is_some_and(|(pixels, _)| std::ptr::eq(pixels, source));
        if !original {
            return score(source, shown, width, height);
        }
        let found = self
            .source_cache
            .lock()
            .ok()
            .and_then(|cache| cache.find(index));
        let picture = match found {
            Some(picture) => picture,
            None => {
                // Reference construction uses Rayon. Never hold the cache lock across it:
                // a nested candidate can request this same source before its owner resumes.
                let prepared = Arc::new(SourcePicture::new(source, width, height)?);
                match self.source_cache.lock() {
                    Ok(mut cache) => cache.retain(index, prepared, SOURCE_CACHE_BYTES),
                    Err(_) => prepared,
                }
            }
        };
        picture.compare(shown)
    }

    /// The source frame playing at `time` (in centiseconds, as a fraction of two times
    /// `samples`: `numerator / (2 * samples)` of the total).
    fn source_at(&self, numerator: u64) -> usize {
        let scaled = numerator * self.total;
        let denominator = 2 * self.samples as u64;
        self.starts
            .partition_point(|&start| start * denominator <= scaled)
            .saturating_sub(1)
    }
}

/// Source playback advances with candidate/source overlaps. Only the currently
/// shown reference canvas is retained; canonical builder and closed-loop input
/// can borrow the original pictures directly.
struct Reference<'a> {
    source: &'a Animation,
    screen: Option<Screen>,
    next: usize,
}

impl<'a> Reference<'a> {
    fn new(source: &'a Animation, steady: bool) -> Self {
        let screen = if steady && source.structure().is_some() {
            source.cycle().filter(|info| !info.closed).map(|info| {
                let (w, h) = source.canvas();
                let pixels = (0..usize::from(w) * usize::from(h))
                    .map(|p| info.original_end(source, p))
                    .collect();
                Screen::from_canvas(w, h, pixels)
            })
        } else {
            None
        };
        Self {
            source,
            screen,
            next: 0,
        }
    }

    fn at(&mut self, index: usize) -> &[Px] {
        let Some(screen) = &mut self.screen else {
            return self.source.frame(index).expect("reference index").0;
        };
        let structure = self.source.structure().expect("replayed reference");
        debug_assert!(index + 1 >= self.next);
        while self.next <= index {
            if self.next > 0 {
                let old = &structure.frames[self.next - 1];
                screen.dispose(old.rect, old.disposal);
            }
            let frame = &structure.frames[self.next];
            screen.draw(
                frame.rect,
                &frame.indices,
                structure.table_of(frame),
                frame.transparent,
                frame.disposal,
            );
            self.next += 1;
        }
        screen.canvas()
    }
}

fn combine(first: Verdict, steady: Verdict) -> Verdict {
    match (first, steady) {
        (
            Verdict::Scored {
                mean: a,
                worst: b,
                target,
                worst_allowance,
            },
            Verdict::Scored {
                mean: c, worst: d, ..
            },
        ) => Verdict::Scored {
            mean: a.min(c),
            worst: b.min(d),
            target,
            worst_allowance,
        },
        (_, verdict @ Verdict::Fail(_)) => verdict,
        (verdict, _) => verdict,
    }
}

struct FrameFeedback<'a> {
    minimum: f64,
    only: Option<&'a [usize]>,
    below: Vec<bool>,
}

impl Ssimulacra2Judge<'_> {
    /// With a passing first-iteration alpha gate, an incoming value can only
    /// affect a displayed pixel that was transparent in the first iteration.
    /// If both terminal canvases clear all those coordinates, both timelines
    /// repeat their first pictures exactly, including RGB and Previous restores.
    fn repeats_first(&self, screen: &Screen) -> bool {
        self.source
            .cycle()
            .is_none_or(|info| info.closed && info.transparent_end(screen.canvas()))
    }

    /// Assess steady repeated playback after an independently checked first
    /// iteration. None means no additional score is needed: the source is
    /// once-only, entirely opaque, or both terminal canvases prove that the
    /// first displayed timelines repeat unchanged.
    /// This retains canvases, never a second complete animation.
    pub fn assess_steady(&self, bytes: &[u8]) -> Result<Option<Verdict>, JudgeError> {
        if self.source.cycle().is_none() {
            return Ok(None);
        }
        let (w, h) = self.source.canvas();
        let mut screen = Screen::new(w, h);
        let warm = self.pass(bytes, &mut screen, None)?;
        if !warm.passes() {
            return Ok(Some(warm));
        }
        if self.repeats_first(&screen) {
            return Ok(None);
        }
        self.pass(bytes, &mut screen, Some(Reference::new(self.source, true)))
            .map(Some)
    }

    fn pass(
        &self,
        bytes: &[u8],
        screen: &mut Screen,
        reference: Option<Reference<'_>>,
    ) -> Result<Verdict, JudgeError> {
        self.evaluate(bytes, screen, reference, None)
    }

    fn evaluate(
        &self,
        bytes: &[u8],
        screen: &mut Screen,
        mut reference: Option<Reference<'_>>,
        mut feedback: Option<&mut FrameFeedback<'_>>,
    ) -> Result<Verdict, JudgeError> {
        let (w, h) = self.source.canvas();
        let (width, height) = (usize::from(w), usize::from(h));
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::Indexed);
        options.set_memory_limit(gif::MemoryLimit::Bytes(
            NonZeroU64::new(width as u64 * height as u64 + 4096).expect("not zero"),
        ));
        let mut decoder = options
            .read_info(bytes)
            .map_err(|e| JudgeError(format!("output does not decode: {e}")))?;
        if (decoder.width(), decoder.height()) != (w, h) {
            return Ok(Verdict::Fail(FloorFailure::Structure));
        }
        let global: Option<Vec<[u8; 3]>> = decoder
            .global_palette()
            .map(|t| t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
        let mut errors = Vec::new();
        let mut time = 0u64;
        let denominator = 2 * self.samples as u64;
        let mut next_sample = 0usize;
        let mut first_overlap = 0usize;
        let mut scores = Vec::with_capacity(self.samples);
        let trace_all = std::env::var_os("TINYGIF_TRACE_ALL_FRAMES").is_some();
        let trace_samples = std::env::var_os("TINYGIF_TRACE_SAMPLES").is_some();
        while let Some(frame) = decoder
            .read_next_frame()
            .map_err(|e| JudgeError(format!("output does not decode: {e}")))?
        {
            let rect = Rect {
                x: frame.left,
                y: frame.top,
                w: frame.width,
                h: frame.height,
            };
            if rect.area() == 0 || rect.clipped(w, h) != Some(rect) {
                return Ok(Verdict::Fail(FloorFailure::Structure));
            }
            let local: Option<Vec<[u8; 3]>> = frame
                .palette
                .as_ref()
                .map(|t| t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
            let Some(table) = local.as_deref().or(global.as_deref()) else {
                return Ok(Verdict::Fail(FloorFailure::Structure));
            };
            let disposal = crate::decode::disposal_of(frame.dispose);
            screen.draw(rect, &frame.buffer, table, frame.transparent, disposal);
            let end = time + u64::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
            if end > self.total {
                return Ok(Verdict::Fail(FloorFailure::Structure));
            }
            if let Some(reference) = &mut reference {
                while first_overlap < self.starts.len()
                    && self.starts[first_overlap]
                        + u64::from(
                            self.source
                                .frame(first_overlap)
                                .expect("source index")
                                .1
                                .centiseconds(),
                        )
                        <= time
                {
                    first_overlap += 1;
                }
                let mut k = first_overlap;
                while k < self.starts.len() && self.starts[k] < end {
                    let pixels = reference.at(k);
                    let identical = pixels == screen.canvas();
                    if let Some(feedback) = &mut feedback {
                        if !feedback.below[k]
                            && feedback.only.is_none_or(|indices| indices.contains(&k))
                            && if identical {
                                100.0 < feedback.minimum
                            } else {
                                self.floor_frame(
                                    k,
                                    pixels,
                                    screen.canvas(),
                                    width,
                                    height,
                                    &mut errors,
                                )
                                .is_some()
                                    || self.score_frame(
                                        k,
                                        pixels,
                                        screen.canvas(),
                                        width,
                                        height,
                                    )? < feedback.minimum
                            }
                        {
                            feedback.below[k] = true;
                        }
                        k += 1;
                        continue;
                    }
                    if !identical {
                        if let Some(failure) =
                            self.floor_frame(k, pixels, screen.canvas(), width, height, &mut errors)
                        {
                            return Ok(Verdict::Fail(failure));
                        }
                    }
                    // Each sampled moment belongs to exactly one overlap. Score
                    // that pair once even if several moments land in it. Exact
                    // displayed pixels prove every floor and the ruler's 100.
                    let mut value = identical.then_some(100.0);
                    while next_sample < self.samples
                        && (2 * next_sample as u64 + 1) * self.total < end * denominator
                    {
                        let index = self.source_at(2 * next_sample as u64 + 1);
                        if index > k {
                            break;
                        }
                        if index < k {
                            return Ok(Verdict::Fail(FloorFailure::Structure));
                        }
                        let found = match value {
                            Some(v) => v,
                            None => {
                                let v =
                                    self.score_frame(k, pixels, screen.canvas(), width, height)?;
                                value = Some(v);
                                v
                            }
                        };
                        if trace_samples {
                            eprintln!(
                                "sample {next_sample}: source frame {} score {found:.4}",
                                k + 1
                            );
                        }
                        scores.push(found);
                        next_sample += 1;
                    }
                    if trace_all {
                        eprintln!(
                            "source frame {} score {:.4}",
                            k + 1,
                            match value {
                                Some(v) => v,
                                None =>
                                    self.score_frame(k, pixels, screen.canvas(), width, height)?,
                            }
                        );
                    }
                    k += 1;
                }
            }
            time = end;
            screen.dispose(rect, disposal);
        }
        let repeat = match decoder.repeat() {
            gif::Repeat::Infinite => crate::Repeat::Infinite,
            gif::Repeat::Finite(0) => crate::Repeat::Once,
            gif::Repeat::Finite(n) => crate::Repeat::Times(n),
        };
        if time != self.total
            || repeat != self.source.repeat()
            || (reference.is_some() && feedback.is_none() && scores.len() != self.samples)
        {
            return Ok(Verdict::Fail(FloorFailure::Structure));
        }
        if reference.is_none() || feedback.is_some() {
            return Ok(Verdict::Scored {
                mean: 100.0,
                worst: 100.0,
                target: self.target,
                worst_allowance: WORST_ALLOWANCE,
            });
        }
        Ok(Verdict::Scored {
            mean: scores.iter().sum::<f64>() / scores.len() as f64,
            worst: scores.iter().copied().fold(f64::INFINITY, f64::min),
            target: self.target,
            worst_allowance: WORST_ALLOWANCE,
        })
    }
}

/// A pixel over a background, as the 8-bit channels both the floors and the score use.
#[inline]
fn over(px: Px, background: u8) -> [u8; 3] {
    if px.is_transparent() {
        [background; 3]
    } else {
        px.to_rgb()
    }
}

/// Squared error of every pixel summed over its channels, with transparent drawn as black.
fn squared_errors(a: &[Px], b: &[Px], out: &mut Vec<u32>) {
    out.clear();
    out.extend(a.iter().zip(b).map(|(&p, &q)| {
        let (p, q) = (over(p, 0), over(q, 0));
        (0..3)
            .map(|c| u32::from(p[c].abs_diff(q[c])).pow(2))
            .sum::<u32>()
    }));
}

fn db(sum: u64, values: u64) -> f64 {
    if sum == 0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / (sum as f64 / values as f64)).log10()
    }
}

/// The floor an output frame breaks against its source frame, if any.
fn floor_failure(
    source: &[Px],
    shown: &[Px],
    width: usize,
    height: usize,
    errors: &mut Vec<u32>,
) -> Option<FloorFailure> {
    if source
        .iter()
        .zip(shown)
        .any(|(a, b)| a.is_transparent() != b.is_transparent())
    {
        return Some(FloorFailure::Structure);
    }
    squared_errors(source, shown, errors);
    let total: u64 = errors.iter().map(|&e| u64::from(e)).sum();
    if db(total, errors.len() as u64 * 3) < MIN_PSNR_DB {
        return Some(FloorFailure::Psnr);
    }
    let starts = |len: usize| {
        let last = len.saturating_sub(BLOCK);
        (0..last).step_by(BLOCK).chain(std::iter::once(last))
    };
    for top in starts(height) {
        for left in starts(width) {
            let (bottom, right) = ((top + BLOCK).min(height), (left + BLOCK).min(width));
            let mut sum = 0u64;
            for y in top..bottom {
                sum += errors[y * width + left..y * width + right]
                    .iter()
                    .map(|&e| u64::from(e))
                    .sum::<u64>();
            }
            if db(sum, ((bottom - top) * (right - left) * 3) as u64) < MIN_BLOCK_DB {
                return Some(FloorFailure::WorstBlock);
            }
        }
    }
    if block_ssim(source, shown, width, height).is_none_or(|value| value < 800_000) {
        return Some(FloorFailure::Ssim);
    }
    None
}

fn block_ssim(input: &[Px], output: &[Px], width: usize, height: usize) -> Option<u32> {
    let expected_len = width.checked_mul(height)?;
    if input.len() != expected_len || output.len() != expected_len || expected_len == 0 {
        return None;
    }

    const BLOCK: usize = 8;
    const C1: f64 = 6.5025;
    const C2: f64 = 58.5225;
    let mut score_sum = 0.0;
    let mut block_count = 0usize;
    let mut input_values = [0.0; BLOCK * BLOCK];
    let mut output_values = [0.0; BLOCK * BLOCK];

    for block_y in (0..height).step_by(BLOCK) {
        for block_x in (0..width).step_by(BLOCK) {
            let end_y = (block_y + BLOCK).min(height);
            let end_x = (block_x + BLOCK).min(width);
            let count = (end_y - block_y) * (end_x - block_x);
            if count == 0 {
                continue;
            }

            let mut used = 0;
            for y in block_y..end_y {
                for x in block_x..end_x {
                    let offset = y * width + x;
                    input_values[used] = luma(input[offset]);
                    output_values[used] = luma(output[offset]);
                    used += 1;
                }
            }

            let input_luma = &input_values[..count];
            let output_luma = &output_values[..count];
            let count_f64 = count as f64;
            let input_mean = input_luma.iter().sum::<f64>() / count_f64;
            let output_mean = output_luma.iter().sum::<f64>() / count_f64;
            let mut input_variance = 0.0;
            let mut output_variance = 0.0;
            let mut covariance = 0.0;
            for (left, right) in input_luma.iter().zip(output_luma.iter()) {
                let left_delta = left - input_mean;
                let right_delta = right - output_mean;
                input_variance += left_delta * left_delta;
                output_variance += right_delta * right_delta;
                covariance += left_delta * right_delta;
            }
            let divisor = count.saturating_sub(1).max(1) as f64;
            input_variance /= divisor;
            output_variance /= divisor;
            covariance /= divisor;

            let numerator = (2.0 * input_mean * output_mean + C1) * (2.0 * covariance + C2);
            let denominator = (input_mean * input_mean + output_mean * output_mean + C1)
                * (input_variance + output_variance + C2);
            score_sum += if denominator > 0.0 {
                (numerator / denominator).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            block_count += 1;
        }
    }

    (block_count > 0)
        .then(|| ((score_sum / block_count as f64).clamp(0.0, 1.0) * 1_000_000.0).round() as u32)
}

fn luma(pixel: Px) -> f64 {
    let rgb = pixel.to_rgb();
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

#[cfg(test)]
fn frame_for_score(
    pixels: &[Px],
    background: u8,
    width: usize,
    height: usize,
) -> Result<ssimulacra2::LinearRgb, JudgeError> {
    let linear = srgb_to_linear();
    let data: Vec<[f32; 3]> = pixels
        .iter()
        .map(|&p| {
            let c = over(p, background);
            [
                linear[usize::from(c[0])],
                linear[usize::from(c[1])],
                linear[usize::from(c[2])],
            ]
        })
        .collect();
    ssimulacra2::LinearRgb::new(data, width, height)
        .map_err(|error| JudgeError(format!("SSIMULACRA2 input: {error:?}")))
}

/// Cache the dependency's exact transfer results for the 8-bit input domain.
/// Equal BT.709 primaries require no cross-channel transform.
#[cfg(test)]
fn srgb_to_linear() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let ramp = (0..=255u8).map(|v| [f32::from(v) / 255.0; 3]).collect();
        let rgb = ssimulacra2::Rgb::new(
            ramp,
            256,
            1,
            ssimulacra2::TransferCharacteristic::SRGB,
            ssimulacra2::ColorPrimaries::BT709,
        )
        .expect("a 256x1 sRGB ramp");
        let linear = ssimulacra2::LinearRgb::try_from(rgb).expect("sRGB converts to linear");
        std::array::from_fn(|i| linear.data()[i][0])
    })
}

fn score(source: &[Px], shown: &[Px], width: usize, height: usize) -> Result<f64, JudgeError> {
    SourcePicture::new(source, width, height)?.compare(shown)
}

fn rgb_for_score(pixels: &[Px], background: u8) -> Vec<u8> {
    pixels
        .iter()
        .flat_map(|&pixel| over(pixel, background))
        .collect()
}

#[cfg(test)]
fn frozen_score(
    source: &[Px],
    shown: &[Px],
    width: usize,
    height: usize,
) -> Result<f64, JudgeError> {
    let transparent = source.iter().any(|p| p.is_transparent());
    let mut lowest = f64::INFINITY;
    for background in [0u8, 255] {
        if background == 255 && !transparent {
            break;
        }
        let value = ssimulacra2::compute_frame_ssimulacra2(
            frame_for_score(source, background, width, height)?,
            frame_for_score(shown, background, width, height)?,
        )
        .map_err(|error| JudgeError(format!("SSIMULACRA2 failed: {error:?}")))?;
        lowest = lowest.min(value);
    }
    Ok(lowest)
}

impl Judge for Ssimulacra2Judge<'_> {
    fn extra_memory_bytes(&self) -> u64 {
        SOURCE_CACHE_BYTES + self.floor_cache.as_ref().map_or(0, |_| FLOOR_CACHE_BYTES)
    }
    fn supports_frame_feedback(&self) -> bool {
        true
    }

    fn frames_below(
        &self,
        bytes: &[u8],
        minimum: f64,
        only: Option<&[usize]>,
    ) -> Result<Option<Vec<usize>>, JudgeError> {
        if only.is_some_and(|indices| indices.iter().any(|&k| k >= self.source.frame_count())) {
            return Ok(None);
        }
        let mut feedback = FrameFeedback {
            minimum,
            only,
            below: vec![false; self.source.frame_count()],
        };
        let (w, h) = self.source.canvas();
        let mut screen = Screen::new(w, h);
        let first = self.evaluate(
            bytes,
            &mut screen,
            Some(Reference::new(self.source, false)),
            Some(&mut feedback),
        )?;
        if !first.passes() {
            return Ok(None);
        }
        // Only a complete passing feedback pass proves the first-iteration masks.
        // With the same closed terminal canvases as assess(), its pictures repeat
        // exactly. Partial checks and failures still need the carried iteration.
        let complete_pass = only.is_none() && !feedback.below.iter().any(|&bad| bad);
        if self.source.cycle().is_some() && !(complete_pass && self.repeats_first(&screen)) {
            let steady = self.evaluate(
                bytes,
                &mut screen,
                Some(Reference::new(self.source, true)),
                Some(&mut feedback),
            )?;
            if !steady.passes() {
                return Ok(None);
            }
        }
        Ok(Some(
            feedback
                .below
                .into_iter()
                .enumerate()
                .filter_map(|(k, bad)| bad.then_some(k))
                .collect(),
        ))
    }

    fn assess(&self, bytes: &[u8]) -> Result<Verdict, JudgeError> {
        let mut screen = Screen::new(self.source.canvas().0, self.source.canvas().1);
        let first = self.pass(bytes, &mut screen, Some(Reference::new(self.source, false)))?;
        if !first.passes() || self.repeats_first(&screen) {
            return Ok(first);
        }
        let steady = self.pass(bytes, &mut screen, Some(Reference::new(self.source, true)))?;
        Ok(combine(first, steady))
    }
}

#[cfg(test)]
impl Ssimulacra2Judge<'_> {
    fn frozen_first(&self, bytes: &[u8]) -> Result<Verdict, JudgeError> {
        let (w, h) = self.source.canvas();
        let (width, height) = (usize::from(w), usize::from(h));
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::Indexed);
        options.set_memory_limit(gif::MemoryLimit::Bytes(
            NonZeroU64::new(width as u64 * height as u64 + 4096).expect("not zero"),
        ));
        let mut decoder = options
            .read_info(bytes)
            .map_err(|e| JudgeError(format!("output does not decode: {e}")))?;
        if (decoder.width(), decoder.height()) != (w, h) {
            return Ok(Verdict::Fail(FloorFailure::Structure));
        }
        let global: Option<Vec<[u8; 3]>> = decoder
            .global_palette()
            .map(|t| t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());

        let mut screen = Screen::new(w, h);
        let mut errors: Vec<u32> = Vec::new();
        // The pictures at the sampled moments: (sample, source frame, shown canvas).
        let mut taken: Vec<(usize, Vec<Px>)> = Vec::new();
        let mut time = 0u64;
        let denominator = 2 * self.samples as u64;
        let mut next_sample = 0usize;
        let mut first_overlap = 0usize;
        let trace_all_frames = std::env::var_os("TINYGIF_TRACE_ALL_FRAMES").is_some();

        while let Some(frame) = decoder
            .read_next_frame()
            .map_err(|e| JudgeError(format!("output does not decode: {e}")))?
        {
            let rect = Rect {
                x: frame.left,
                y: frame.top,
                w: frame.width,
                h: frame.height,
            };
            if rect.area() == 0 || rect.clipped(w, h) != Some(rect) {
                return Ok(Verdict::Fail(FloorFailure::Structure));
            }
            let local: Option<Vec<[u8; 3]>> = frame
                .palette
                .as_ref()
                .map(|t| t.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
            let Some(table) = local.as_deref().or(global.as_deref()) else {
                return Ok(Verdict::Fail(FloorFailure::Structure));
            };
            let disposal = crate::decode::disposal_of(frame.dispose);
            screen.draw(rect, &frame.buffer, table, frame.transparent, disposal);
            let length = u64::from(PlayedDelay::from_centiseconds(frame.delay).centiseconds());
            let end = time + length;

            // Against every source frame this one plays with.
            while first_overlap < self.starts.len()
                && self.starts[first_overlap]
                    + u64::from(
                        self.source
                            .frame(first_overlap)
                            .expect("in range")
                            .1
                            .centiseconds(),
                    )
                    <= time
            {
                first_overlap += 1;
            }
            let mut k = first_overlap;
            while k < self.starts.len() && self.starts[k] < end {
                let (pixels, _) = self.source.frame(k).expect("in range");
                if let Some(failure) =
                    floor_failure(pixels, screen.canvas(), width, height, &mut errors)
                {
                    if trace_all_frames {
                        eprintln!("source frame {} floor failure {failure:?}", k + 1);
                    }
                    return Ok(Verdict::Fail(failure));
                }
                if trace_all_frames {
                    let value = frozen_score(pixels, screen.canvas(), width, height)?;
                    eprintln!("source frame {} score {value:.4}", k + 1);
                }
                k += 1;
            }
            // The sampled moments inside this frame.
            while next_sample < self.samples
                && ((2 * next_sample as u64 + 1) * self.total) < end * denominator
            {
                if (2 * next_sample as u64 + 1) * self.total >= time * denominator {
                    taken.push((next_sample, screen.canvas().to_vec()));
                }
                next_sample += 1;
            }
            time = end;
            screen.dispose(rect, disposal);
        }
        if time != self.total || taken.len() != self.samples {
            return Ok(Verdict::Fail(FloorFailure::Structure));
        }

        let mut scores = Vec::with_capacity(taken.len());
        let trace_samples = std::env::var_os("TINYGIF_TRACE_SAMPLES").is_some();
        for (sample, shown) in &taken {
            let k = self.source_at(2 * *sample as u64 + 1);
            let (pixels, _) = self.source.frame(k).expect("in range");
            let value = frozen_score(pixels, shown, width, height)?;
            if trace_samples {
                eprintln!("sample {sample}: source frame {} score {value:.4}", k + 1);
            }
            scores.push(value);
        }
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        let worst = scores.iter().copied().fold(f64::INFINITY, f64::min);
        Ok(Verdict::Scored {
            mean,
            worst,
            target: self.target,
            worst_allowance: WORST_ALLOWANCE,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DecodeLimits, Fidelity, Options};

    #[test]
    fn floor_memo_is_opt_in_and_disabling_it_releases_its_budget() {
        let source = flat(8, 8, Px::opaque(100, 100, 100), 1);
        let judge = Ssimulacra2Judge::new(&source, 75.0).unwrap();
        assert!(judge.floor_cache.is_none());
        assert_eq!(judge.extra_memory_bytes(), SOURCE_CACHE_BYTES);
        let original = source.frame(0).unwrap().0;
        let shown = vec![Px::opaque(101, 100, 100); 64];
        let expected = floor_failure(original, &shown, 8, 8, &mut Vec::new());
        assert_eq!(
            judge.floor_frame(0, original, &shown, 8, 8, &mut Vec::new()),
            expected
        );
        let enabled = judge.with_floor_cache(true);
        assert_eq!(
            enabled.floor_frame(0, original, &shown, 8, 8, &mut Vec::new()),
            expected
        );
        assert!(enabled.floor_cache.as_ref().unwrap().lock().unwrap().bytes > 0);
        assert_eq!(
            enabled.extra_memory_bytes(),
            SOURCE_CACHE_BYTES + FLOOR_CACHE_BYTES
        );
        let disabled = enabled.with_floor_cache(false);
        assert!(disabled.floor_cache.is_none());
        assert_eq!(disabled.extra_memory_bytes(), SOURCE_CACHE_BYTES);
    }

    #[test]
    fn floor_cache_reuses_passes_and_failures_without_rescanning() {
        let source = flat(8, 8, Px::opaque(100, 100, 100), 1);
        let judge = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        let original = source.frame(0).unwrap().0;
        let mut coloured = original.to_vec();
        coloured[0] = Px::opaque(101, 100, 100);
        let mut transparent = coloured.clone();
        transparent[0] = Px::TRANSPARENT;
        for shown in [coloured, transparent, vec![Px::opaque(0, 0, 0); 64]] {
            let expected = floor_failure(original, &shown, 8, 8, &mut Vec::new());
            let mut errors = Vec::new();
            assert_eq!(
                judge.floor_frame(0, original, &shown, 8, 8, &mut errors),
                expected
            );
            // A hit must leave even the scratch buffer untouched.
            errors = vec![u32::MAX];
            assert_eq!(
                judge.floor_frame(0, original, &shown, 8, 8, &mut errors),
                expected
            );
            assert_eq!(errors, [u32::MAX]);
        }
        let cache = judge.floor_cache.as_ref().unwrap().lock().unwrap();
        assert_eq!((cache.hits, cache.misses, cache.len), (3, 3, 3));
        assert_eq!(
            judge.extra_memory_bytes(),
            SOURCE_CACHE_BYTES + FLOOR_CACHE_BYTES
        );
    }

    #[test]
    fn floor_cache_requires_exact_pixels_even_when_fingerprints_collide() {
        let shown = vec![Px::opaque(0, 0, 0); 64];
        let key = FloorKey::new(0, 8, 8, &shown);
        let mut cache = FloorCache::default();
        cache.retain(key, &shown, None);
        for changed in [Px::opaque(0, 0, 1), Px::TRANSPARENT] {
            let mut different = shown.clone();
            different[37] = changed;
            // Pixel 37 is outside the bounded tag. A real tag collision must
            // still miss, without relying on a forged fingerprint alone.
            assert!(FloorKey::new(0, 8, 8, &different) == key);
            // Supply the same fingerprint deliberately, including black vs transparent.
            assert_eq!(cache.find(key, &different), None);
            cache.retain(key, &different, Some(FloorFailure::Structure));
            assert_eq!(
                cache.find(key, &different),
                Some(Some(FloorFailure::Structure))
            );
            assert_eq!(cache.find(key, &shown), Some(None));
        }
        for other in [
            FloorKey { index: 1, ..key },
            FloorKey {
                width: 16,
                height: 4,
                ..key
            },
        ] {
            assert_eq!(cache.find(other, &shown), None);
        }
    }

    #[test]
    fn floor_cache_bounds_payload_and_metadata_and_evicts_fifo() {
        let shown = vec![Px::opaque(1, 2, 3); 64];
        let bytes = (shown.len() * std::mem::size_of::<Px>()) as u64;
        let key = |index| FloorKey::new(index, 8, 8, &shown);
        let mut cache = FloorCache {
            payload_limit: bytes - 1,
            ..FloorCache::default()
        };
        cache.retain(key(0), &shown, None);
        assert_eq!((cache.len, cache.bytes), (0, 0));
        cache.payload_limit = bytes * 2;
        cache.retain(key(0), &shown, None);
        cache.retain(key(1), &shown, Some(FloorFailure::Psnr));
        assert_eq!(cache.find(key(0), &shown), Some(None));
        cache.retain(key(2), &shown, None);
        assert_eq!(cache.find(key(0), &shown), None); // A hit did not refresh FIFO order.
        assert_eq!(cache.find(key(1), &shown), Some(Some(FloorFailure::Psnr)));
        assert_eq!(cache.find(key(2), &shown), Some(None));
        cache.retain(key(2), &shown, None);
        assert_eq!((cache.len, cache.bytes), (2, bytes * 2));
        let oversized = vec![Px::TRANSPARENT; 129];
        cache.retain(key(3), &oversized, None);
        assert_eq!((cache.len, cache.bytes), (2, bytes * 2));
        // An entry needing the whole payload evicts both smaller planes.
        let larger = vec![Px::TRANSPARENT; 128];
        cache.retain(key(4), &larger, None);
        assert_eq!((cache.len, cache.bytes), (1, bytes * 2));

        let mut cache = FloorCache::default();
        for index in 0..FLOOR_CACHE_ENTRIES + 3 {
            cache.retain(key(index), &shown, None);
            assert!(
                cache.bytes + std::mem::size_of::<Mutex<FloorCache>>() as u64 <= FLOOR_CACHE_BYTES
            );
        }
        assert_eq!(cache.len, FLOOR_CACHE_ENTRIES);
        assert_eq!(cache.bytes, bytes * FLOOR_CACHE_ENTRIES as u64);
        for index in 0..3 {
            assert_eq!(cache.find(key(index), &shown), None);
        }
        assert_eq!(cache.find(key(3), &shown), Some(None));
    }

    #[test]
    fn floor_cache_bypasses_steady_and_copied_source_references() {
        let stream = |colour| {
            let mut bytes = Vec::new();
            {
                let mut writer =
                    gif::Encoder::new(&mut bytes, 8, 8, &[0, 0, 0, colour, 100, 100]).unwrap();
                writer.set_repeat(gif::Repeat::Infinite).unwrap();
                for index in [0, 1] {
                    writer
                        .write_frame(&gif::Frame {
                            width: 8,
                            height: 8,
                            delay: 10,
                            transparent: Some(0),
                            dispose: gif::DisposalMethod::Keep,
                            buffer: std::borrow::Cow::Owned(vec![index; 64]),
                            ..Default::default()
                        })
                        .unwrap();
                }
            }
            bytes
        };
        let source = Animation::decode(&stream(100), DecodeLimits::default()).unwrap();
        assert!(!source.cycle().unwrap().closed);
        let judge = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        let original = source.frame(0).unwrap().0;
        let mut replay = Reference::new(&source, true);
        let steady = replay.at(0);
        assert_ne!(original, steady);
        assert_eq!(
            judge.floor_frame(0, original, original, 8, 8, &mut Vec::new()),
            None
        );
        let copied = original.to_vec();
        for reference in [steady, copied.as_slice()] {
            let expected = floor_failure(reference, original, 8, 8, &mut Vec::new());
            assert_eq!(
                judge.floor_frame(0, reference, original, 8, 8, &mut Vec::new()),
                expected
            );
        }
        // A steady failure cannot poison the first-iteration passing entry either.
        assert_eq!(
            judge.floor_frame(0, original, original, 8, 8, &mut Vec::new()),
            None
        );
        let cache = judge.floor_cache.as_ref().unwrap().lock().unwrap();
        assert_eq!((cache.hits, cache.misses, cache.len), (1, 1, 1));
        drop(cache);
        let uncached = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        uncached
            .floor_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .payload_limit = 0;
        for bytes in [stream(101), stream(0)] {
            for _ in 0..2 {
                assert_eq!(
                    judge.assess(&bytes).unwrap(),
                    uncached.assess(&bytes).unwrap()
                );
                assert_eq!(
                    judge.assess_steady(&bytes).unwrap(),
                    uncached.assess_steady(&bytes).unwrap()
                );
                assert_eq!(
                    judge.frames_below(&bytes, 80.0, None).unwrap(),
                    uncached.frames_below(&bytes, 80.0, None).unwrap()
                );
            }
        }
    }

    #[test]
    fn concurrent_floor_misses_keep_results_and_one_entry_per_key() {
        let source = flat(8, 8, Px::opaque(100, 100, 100), 1);
        let original = source.frame(0).unwrap().0;
        for shown in [
            vec![Px::opaque(101, 100, 100); 64],
            vec![Px::TRANSPARENT; 64],
        ] {
            let expected = floor_failure(original, &shown, 8, 8, &mut Vec::new());
            let judge = Ssimulacra2Judge::new(&source, 75.0)
                .unwrap()
                .with_floor_cache(true);
            let barrier = std::sync::Barrier::new(4);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    let (judge, shown, barrier) = (&judge, &shown, &barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        for _ in 0..12 {
                            assert_eq!(
                                judge.floor_frame(0, original, shown, 8, 8, &mut Vec::new()),
                                expected
                            );
                        }
                    });
                }
            });
            let cache = judge.floor_cache.as_ref().unwrap().lock().unwrap();
            assert_eq!(cache.len, 1);
            assert!((1..=48).contains(&(cache.hits + cache.misses)));
            let hits = cache.hits;
            drop(cache);
            assert_eq!(
                judge.floor_frame(0, original, &shown, 8, 8, &mut Vec::new()),
                expected
            );
            assert_eq!(
                judge.floor_cache.as_ref().unwrap().lock().unwrap().hits,
                hits + 1
            );
        }
    }

    #[test]
    fn a_busy_floor_cache_never_blocks_validation() {
        let source = flat(8, 8, Px::opaque(100, 100, 100), 1);
        let judge = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        let original = source.frame(0).unwrap().0;
        let shown = vec![Px::opaque(101, 100, 100); 64];
        let expected = floor_failure(original, &shown, 8, 8, &mut Vec::new());
        let guard = judge.floor_cache.as_ref().unwrap().lock().unwrap();
        assert_eq!(
            judge.floor_frame(0, original, &shown, 8, 8, &mut Vec::new()),
            expected
        );
        assert_eq!(guard.len, 0);
    }

    #[test]
    fn floor_cache_preserves_verdicts_scores_timing_repeat_and_feedback() {
        let source = flat(8, 8, Px::opaque(100, 100, 100), 2);
        let cached = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        let uncached = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        uncached
            .floor_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .payload_limit = 0;
        for (colour, delay, repeat) in [
            (Px::opaque(101, 100, 100), 10, crate::Repeat::Once),
            (Px::opaque(0, 0, 0), 10, crate::Repeat::Once),
            (Px::TRANSPARENT, 10, crate::Repeat::Once),
            (Px::opaque(101, 100, 100), 20, crate::Repeat::Once),
            (Px::opaque(101, 100, 100), 10, crate::Repeat::Infinite),
        ] {
            let mut builder = Animation::builder(8, 8).repeat(repeat);
            for _ in 0..2 {
                builder
                    .push_pixels(vec![colour; 64], PlayedDelay::from_centiseconds(delay))
                    .unwrap();
            }
            let bytes = crate::encode(&builder.finish().unwrap(), &Options::new(Fidelity::Exact))
                .unwrap()
                .bytes;
            for _ in 0..2 {
                assert_eq!(
                    cached.assess(&bytes).unwrap(),
                    uncached.assess(&bytes).unwrap()
                );
                assert_eq!(
                    cached.assess_steady(&bytes).unwrap(),
                    uncached.assess_steady(&bytes).unwrap()
                );
                assert_eq!(
                    cached.frames_below(&bytes, 80.0, None).unwrap(),
                    uncached.frames_below(&bytes, 80.0, None).unwrap()
                );
            }
        }
        assert!(cached.floor_cache.as_ref().unwrap().lock().unwrap().hits > 0);
        assert_eq!(
            uncached.floor_cache.as_ref().unwrap().lock().unwrap().len,
            0
        );
    }

    #[test]
    fn transfer_lookup_preserves_upstream_pixels_and_score_bits() {
        let reference = |pixels: &[Px], background, width, height| {
            ssimulacra2::Rgb::new(
                pixels
                    .iter()
                    .map(|&p| over(p, background).map(|v| f32::from(v) / 255.0))
                    .collect(),
                width,
                height,
                ssimulacra2::TransferCharacteristic::SRGB,
                ssimulacra2::ColorPrimaries::BT709,
            )
            .unwrap()
        };
        // Each channel takes every 8-bit value, with unequal companion channels.
        let pixels: Vec<_> = (0..=255u8)
            .flat_map(|v| {
                [
                    Px::opaque(v, 17, 223),
                    Px::opaque(41, v, 129),
                    Px::opaque(77, 191, v),
                ]
            })
            .chain([Px::TRANSPARENT; 32])
            .collect();
        for background in [0, 255] {
            let expected =
                ssimulacra2::LinearRgb::try_from(reference(&pixels, background, 40, 20)).unwrap();
            let actual = frame_for_score(&pixels, background, 40, 20).unwrap();
            for (left, right) in expected.data().iter().zip(actual.data()) {
                assert_eq!(left.map(f32::to_bits), right.map(f32::to_bits));
            }
        }
        for (width, height) in [(16usize, 16usize), (31, 19), (64, 33)] {
            let source: Vec<_> = (0..width * height)
                .map(|i| {
                    if i % 17 == 0 {
                        Px::TRANSPARENT
                    } else {
                        Px::opaque((i * 31) as u8, (i * 113) as u8, (i * 7) as u8)
                    }
                })
                .collect();
            let shown: Vec<_> = source
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    if p.is_transparent() {
                        p
                    } else {
                        let c = p.to_rgb();
                        Px::opaque(c[0].saturating_sub((i % 5) as u8), c[1], c[2])
                    }
                })
                .collect();
            for background in [0, 255] {
                let expected = ssimulacra2::compute_frame_ssimulacra2(
                    reference(&source, background, width, height),
                    reference(&shown, background, width, height),
                )
                .unwrap();
                let actual = ssimulacra2::compute_frame_ssimulacra2(
                    frame_for_score(&source, background, width, height).unwrap(),
                    frame_for_score(&shown, background, width, height).unwrap(),
                )
                .unwrap();
                assert_eq!(expected.to_bits(), actual.to_bits());
                let source_rgb = rgb_for_score(&source, background);
                let shown_rgb = rgb_for_score(&shown, background);
                let shared = Ssimulacra2Reference::of(Bitmap::packed(&source_rgb, width, height));
                assert_eq!(
                    expected.to_bits(),
                    shared
                        .compare_bitmap(Bitmap::packed(&shown_rgb, width, height))
                        .to_bits()
                );
            }
        }
    }

    #[test]
    fn source_feature_cache_preserves_scores_bounds_and_replayed_references() {
        let (width, height) = (17u16, 11u16);
        let mut builder = Animation::builder(width, height);
        for frame in 0..12usize {
            let pixels = (0..usize::from(width) * usize::from(height))
                .map(|p| {
                    if p % 17 == 0 {
                        Px::TRANSPARENT
                    } else {
                        Px::opaque((p * 31) as u8, (p * 113) as u8, (p * 7 + frame) as u8)
                    }
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let judge = Ssimulacra2Judge::new(&source, 75.0).unwrap();
        for frame in 0..source.frame_count() {
            let original = source.frame(frame).unwrap().0;
            let shown: Vec<_> = original
                .iter()
                .map(|p| {
                    if p.is_transparent() {
                        *p
                    } else {
                        let [r, g, b] = p.to_rgb();
                        Px::opaque(r, g, b.saturating_sub(1))
                    }
                })
                .collect();
            let expected = frozen_score(original, &shown, width.into(), height.into()).unwrap();
            let actual = judge
                .score_frame(frame, original, &shown, width.into(), height.into())
                .unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        let cached = judge.source_cache.lock().unwrap();
        assert_eq!(cached.entries.len(), SAMPLES);
        assert_eq!(
            cached.bytes,
            cached.entries.iter().map(|(_, p)| p.retained_bytes()).sum()
        );
        assert!(cached.bytes <= SOURCE_CACHE_BYTES);
        let picture = Arc::clone(&cached.entries[0].1);
        let stored = cached.bytes;
        drop(cached);
        let mut small = SourceCache::default();
        small.retain(0, Arc::clone(&picture), picture.retained_bytes() - 1);
        assert!(small.entries.is_empty());
        small.retain(0, Arc::clone(&picture), picture.retained_bytes());
        small.retain(1, Arc::clone(&picture), picture.retained_bytes());
        assert_eq!(small.entries.len(), 1);
        assert_eq!(small.bytes, picture.retained_bytes());
        let original = source.frame(0).unwrap().0;
        let replayed: Vec<_> = original
            .iter()
            .map(|p| {
                if p.is_transparent() {
                    *p
                } else {
                    let [r, g, b] = p.to_rgb();
                    Px::opaque(r.saturating_add(11), g, b)
                }
            })
            .collect();
        let expected = frozen_score(&replayed, original, width.into(), height.into()).unwrap();
        let actual = judge
            .score_frame(0, &replayed, original, width.into(), height.into())
            .unwrap();
        assert_eq!(actual.to_bits(), expected.to_bits());
        let cache = judge.source_cache.lock().unwrap();
        assert_eq!(cache.bytes, stored);
        assert!(Arc::ptr_eq(&cache.entries[0].1, &picture));
    }

    #[test]
    fn concurrent_source_features_keep_frozen_verdicts_without_initialization_waits() {
        use rayon::prelude::*;
        let mut source = Animation::builder(17, 11).repeat(crate::Repeat::Infinite);
        let mut candidate = Animation::builder(17, 11).repeat(crate::Repeat::Infinite);
        for frame in 0..4usize {
            let pixels: Vec<_> = (0..187usize)
                .map(|p| {
                    if p % 17 == 0 {
                        Px::TRANSPARENT
                    } else {
                        Px::opaque((p * 31) as u8, (p * 113) as u8, (p * 7 + frame) as u8)
                    }
                })
                .collect();
            let shown = pixels
                .iter()
                .map(|p| {
                    if p.is_transparent() {
                        *p
                    } else {
                        let [r, g, b] = p.to_rgb();
                        Px::opaque(r, g, b.saturating_sub(1))
                    }
                })
                .collect();
            source
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5))
                .unwrap();
            candidate
                .push_pixels(shown, PlayedDelay::from_centiseconds(5))
                .unwrap();
        }
        let source = source.finish().unwrap();
        let candidate = candidate.finish().unwrap();
        let bytes = crate::encode(&candidate, &Options::new(Fidelity::Exact))
            .unwrap()
            .bytes;
        let frozen = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .frozen_first(&bytes)
            .unwrap();
        assert!(frozen.passes());
        let uncached = Ssimulacra2Judge::new(&source, 75.0)
            .unwrap()
            .with_floor_cache(true);
        uncached
            .floor_cache
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .payload_limit = 0;
        let baseline = uncached.assess(&bytes).unwrap();
        assert_eq!(baseline, frozen);
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let judge = Ssimulacra2Judge::new(&source, 75.0)
                .unwrap()
                .with_floor_cache(true);
            let mut cold_misses = 0;
            let mut cold_hits = 0;
            for warm in [false, true] {
                pool.install(|| {
                    (0..12)
                        .into_par_iter()
                        .for_each(|_| assert_eq!(judge.assess(&bytes).unwrap(), baseline));
                });
                let floors = judge.floor_cache.as_ref().unwrap().lock().unwrap();
                if warm {
                    assert_eq!(floors.misses, cold_misses);
                    assert!(floors.hits > cold_hits);
                } else {
                    assert!(floors.misses > 0);
                    cold_misses = floors.misses;
                    cold_hits = floors.hits;
                }
            }
            let cache = judge.source_cache.lock().unwrap();
            assert!(!cache.entries.is_empty());
            assert!(cache.entries.len() <= SAMPLES && cache.bytes <= SOURCE_CACHE_BYTES);
            drop(cache);
            let floors = judge.floor_cache.as_ref().unwrap().lock().unwrap();
            assert!(floors.hits > 0);
            assert_eq!(floors.len, source.frame_count());
        }
    }

    fn flat(width: u16, height: u16, colour: Px, frames: usize) -> Animation {
        let mut builder = Animation::builder(width, height);
        for _ in 0..frames {
            builder
                .push_pixels(
                    vec![colour; usize::from(width) * usize::from(height)],
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
        }
        builder.finish().unwrap()
    }

    #[test]
    fn an_exact_output_scores_a_hundred() {
        let mut builder = Animation::builder(16, 16);
        for step in 0..4u8 {
            let pixels: Vec<Px> = (0..256usize)
                .map(|i| {
                    if (i + usize::from(step)) % 7 == 0 {
                        Px::TRANSPARENT
                    } else {
                        Px::opaque((i * 3) as u8, (i * 5) as u8, step * 40)
                    }
                })
                .collect();
            builder
                .push_pixels(pixels, PlayedDelay::from_centiseconds(5 + u16::from(step)))
                .unwrap();
        }
        let source = builder.finish().unwrap();
        let exact = crate::encode(&source, &Options::new(Fidelity::Exact)).unwrap();
        let judge = Ssimulacra2Judge::new(&source, 80.0).unwrap();
        match judge.assess(&exact.bytes).unwrap() {
            Verdict::Scored { mean, worst, .. } => {
                assert!(mean > 99.9 && worst > 99.9, "{mean} {worst}")
            }
            other => panic!("{other:?}"),
        }
        // The same bytes decode through the public API as before.
        assert!(Animation::decode(&exact.bytes, DecodeLimits::default()).is_ok());
    }

    #[test]
    fn frame_feedback_names_only_the_damaged_display_frame() {
        let mut source_builder = Animation::builder(16, 16);
        let mut candidate_builder = Animation::builder(16, 16);
        for frame in 0..3u8 {
            let original: Vec<Px> = (0..256usize)
                .map(|pixel| {
                    if pixel % 2 == 0 {
                        Px::opaque(180 + frame * 5, 10, 10)
                    } else {
                        Px::opaque(10, 150 + frame * 5, 10)
                    }
                })
                .collect();
            source_builder
                .push_pixels(original.clone(), PlayedDelay::from_centiseconds(10))
                .unwrap();
            candidate_builder
                .push_pixels(
                    if frame == 1 {
                        vec![Px::opaque(10, 10, 180); 256]
                    } else {
                        original
                    },
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
        }
        let source = source_builder.finish().unwrap();
        let candidate = candidate_builder.finish().unwrap();
        let bytes = crate::encode(&candidate, &Options::new(Fidelity::Exact))
            .unwrap()
            .bytes;
        let judge = Ssimulacra2Judge::new(&source, 75.0).unwrap();
        assert_eq!(
            judge.frames_below(&bytes, 99.0, None).unwrap(),
            Some(vec![1])
        );
        assert_eq!(
            judge.frames_below(&bytes, 99.0, Some(&[0, 2])).unwrap(),
            Some(vec![])
        );
    }

    #[test]
    fn frame_feedback_keeps_an_earlier_bad_overlap_after_the_picture_recovers() {
        let mut source = Animation::builder(16, 16);
        source
            .push_pixels(
                vec![Px::opaque(200, 10, 10); 256],
                PlayedDelay::from_centiseconds(20),
            )
            .unwrap();
        let source = source.finish().unwrap();
        let mut shown = Animation::builder(16, 16);
        for colour in [Px::opaque(10, 10, 200), Px::opaque(200, 10, 10)] {
            shown
                .push_pixels(vec![colour; 256], PlayedDelay::from_centiseconds(10))
                .unwrap();
        }
        let bytes = crate::encode(&shown.finish().unwrap(), &Options::new(Fidelity::Exact))
            .unwrap()
            .bytes;
        let judge = Ssimulacra2Judge::new(&source, 72.0).unwrap();
        assert_eq!(
            judge.frames_below(&bytes, 62.0, None).unwrap(),
            Some(vec![0])
        );
        assert_eq!(
            judge.frames_below(&bytes, 62.0, Some(&[])).unwrap(),
            Some(vec![])
        );
        assert!(judge
            .frames_below(&bytes[..bytes.len() / 2], 62.0, None)
            .is_err());
    }

    #[test]
    fn frame_feedback_includes_floor_failures_above_the_perceptual_minimum() {
        let source = flat(16, 16, Px::opaque(200, 10, 10), 3);
        let mut builder = Animation::builder(16, 16);
        for frame in 0..3 {
            builder
                .push_pixels(
                    vec![
                        if frame == 1 {
                            Px::opaque(10, 10, 200)
                        } else {
                            Px::opaque(200, 10, 10)
                        };
                        256
                    ],
                    PlayedDelay::from_centiseconds(10),
                )
                .unwrap();
        }
        let bytes = crate::encode(&builder.finish().unwrap(), &Options::new(Fidelity::Exact))
            .unwrap()
            .bytes;
        let judge = Ssimulacra2Judge::new(&source, 68.0).unwrap();
        // -100 is below any normal perceptual score: only the floor can nominate frame 2.
        assert_eq!(
            judge.frames_below(&bytes, -100.0, None).unwrap(),
            Some(vec![1])
        );
        assert_eq!(
            judge.frames_below(&bytes, -100.0, Some(&[0, 2])).unwrap(),
            Some(vec![])
        );
    }

    #[test]
    fn a_wrong_mask_or_a_ruined_picture_fails_a_floor() {
        let source = flat(16, 16, Px::opaque(200, 10, 10), 2);
        let transparent = flat(16, 16, Px::TRANSPARENT, 2);
        let dark = flat(16, 16, Px::opaque(10, 10, 200), 2);
        let judge = Ssimulacra2Judge::new(&source, 70.0).unwrap();
        let bytes = |a: &Animation| {
            crate::encode(a, &Options::new(Fidelity::Exact))
                .unwrap()
                .bytes
        };
        assert_eq!(
            judge.assess(&bytes(&transparent)).unwrap(),
            Verdict::Fail(FloorFailure::Structure)
        );
        assert_eq!(
            judge.assess(&bytes(&dark)).unwrap(),
            Verdict::Fail(FloorFailure::Psnr)
        );
    }

    #[test]
    fn tiny_canvases_cannot_be_judged() {
        let source = flat(4, 4, Px::opaque(1, 2, 3), 1);
        assert!(Ssimulacra2Judge::new(&source, 70.0).is_err());
    }

    #[test]
    fn closed_terminal_canvases_reuse_first_scores_but_carried_previous_does_not() {
        fn stream(colour: u8, clear: bool, iterations: usize) -> Vec<u8> {
            let mut bytes = Vec::new();
            {
                let mut writer = gif::Encoder::new(
                    &mut bytes,
                    32,
                    32,
                    &[23, 1, 9, colour, 70, 120, colour + 30, 100, 150],
                )
                .unwrap();
                writer.set_repeat(gif::Repeat::Infinite).unwrap();
                for _ in 0..iterations {
                    for index in 0..4 {
                        writer
                            .write_frame(&gif::Frame {
                                width: 32,
                                height: 32,
                                delay: if index == 0 { 80 } else { 20 },
                                transparent: Some(0),
                                dispose: match index {
                                    0 | 3 => gif::DisposalMethod::Previous,
                                    2 if clear => gif::DisposalMethod::Background,
                                    _ => gif::DisposalMethod::Keep,
                                },
                                buffer: std::borrow::Cow::Owned(
                                    (0..1024)
                                        .map(|p| {
                                            if index % 2 == 0 {
                                                0
                                            } else {
                                                1 + ((p % 32 / 4 + p / 256 + index) % 2) as u8
                                            }
                                        })
                                        .collect(),
                                ),
                                ..Default::default()
                            })
                            .unwrap();
                    }
                }
            }
            bytes
        }
        let source = Animation::decode(&stream(110, true, 1), DecodeLimits::default()).unwrap();
        assert!(source.cycle().unwrap().closed);
        let judge = Ssimulacra2Judge::new(&source, 80.0).unwrap();
        let good = stream(111, true, 1);
        let first = judge.frozen_first(&good).unwrap();
        assert!(first.passes());
        assert!(matches!(first, Verdict::Scored { mean, .. } if mean < 100.0));
        assert_eq!(judge.assess(&good).unwrap(), first);
        assert_eq!(judge.assess_steady(&good).unwrap(), None);
        assert_eq!(
            judge.frames_below(&good, -100.0, None).unwrap(),
            Some(vec![])
        );

        let bad = stream(111, false, 1);
        assert_eq!(judge.frozen_first(&bad).unwrap(), first);
        assert_eq!(
            judge.assess(&bad).unwrap(),
            Verdict::Fail(FloorFailure::Structure)
        );
        assert_eq!(
            judge.assess_steady(&bad).unwrap(),
            Some(Verdict::Fail(FloorFailure::Structure))
        );
        assert_eq!(
            judge.frames_below(&bad, -100.0, None).unwrap(),
            Some(vec![0])
        );
        assert_eq!(
            judge.frames_below(&bad, -100.0, Some(&[0])).unwrap(),
            Some(vec![0])
        );

        // Independent playback includes a terminal Previous after the clear.
        // Removing that clear changes neither first-iteration pictures nor
        // scores, but Previous then restores the carried opaque canvas.
        for clear in [true, false] {
            let (_, frames, _) = zengif::decode_gif(
                &stream(111, clear, 3),
                zengif::Limits::none(),
                &zengif::Unstoppable,
            )
            .unwrap();
            assert_eq!(frames.len(), 12);
            assert_eq!(frames[0].pixels == frames[4].pixels, clear);
            for k in 0..4 {
                assert_eq!(frames[4 + k].pixels, frames[8 + k].pixels);
                if clear {
                    assert_eq!(frames[k].pixels, frames[4 + k].pixels);
                }
            }
        }
    }

    #[test]
    fn sample_moments_are_playback_midpoints() {
        // Frames of 10 and 30 cs: the eight midpoints at 2.5, 7.5, 12.5, ... fall twice on
        // frame 0 and six times on frame 1.
        let mut builder = Animation::builder(8, 8);
        builder
            .push_pixels(
                vec![Px::opaque(1, 1, 1); 64],
                PlayedDelay::from_centiseconds(10),
            )
            .unwrap();
        builder
            .push_pixels(
                vec![Px::opaque(9, 9, 9); 64],
                PlayedDelay::from_centiseconds(30),
            )
            .unwrap();
        let source = builder.finish().unwrap();
        let judge = Ssimulacra2Judge::new(&source, 70.0).unwrap();
        let shown: Vec<usize> = (0..8).map(|s| judge.source_at(2 * s + 1)).collect();
        assert_eq!(shown, vec![0, 0, 1, 1, 1, 1, 1, 1]);
    }
    fn accumulating(colour: u8, repeat: bool) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut palette = vec![23, 1, 9];
            for i in 0..4u8 {
                palette.extend_from_slice(&[
                    40 + i * 25 + (colour - 100),
                    70 + i * 20 + (colour - 100),
                    120 + i * 15 + (colour - 100),
                ]);
            }
            let mut writer = gif::Encoder::new(&mut bytes, 32, 32, &palette).unwrap();
            if repeat {
                writer.set_repeat(gif::Repeat::Infinite).unwrap();
            }
            for (symbol, delay) in [(0, 80), (1, 20)] {
                writer
                    .write_frame(&gif::Frame {
                        width: 32,
                        height: 32,
                        delay,
                        transparent: Some(0),
                        dispose: gif::DisposalMethod::Keep,
                        buffer: std::borrow::Cow::Owned(
                            (0..1024)
                                .map(|i| {
                                    if symbol == 0 {
                                        0
                                    } else {
                                        1 + (i % 32 / 8) as u8
                                    }
                                })
                                .collect(),
                        ),
                        ..Default::default()
                    })
                    .unwrap();
            }
        }
        bytes
    }

    #[test]
    fn actual_steady_ruler_rejects_a_first_loop_pass_without_retaining_a_timeline() {
        let input = accumulating(100, true);
        let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
        let base = source.frame(1).unwrap().0;
        let (delta, expected) = (1..=24u8)
            .find_map(|d| {
                let shown = base
                    .iter()
                    .map(|p| {
                        let [r, g, b] = p.to_rgb();
                        Px::opaque(r + d, g + d, b + d)
                    })
                    .collect::<Vec<_>>();
                let value = score(base, &shown, 32, 32).unwrap();
                (value > 0.0 && value < 99.0).then_some((d, value))
            })
            .expect("a mild structured change has a finite nonexact score");
        let target = expected + (5.0f64).min((100.0 - expected) / 2.0);
        let judge = Ssimulacra2Judge::new(&source, target).unwrap();
        let bad = accumulating(100 + delta, true);
        let mut screen = Screen::new(32, 32);
        let first = judge
            .pass(&bad, &mut screen, Some(Reference::new(&source, false)))
            .unwrap();
        assert!(first.passes());
        assert_eq!(
            judge.frames_below(&bad, expected + 0.1, None).unwrap(),
            Some(vec![0, 1])
        );
        assert_eq!(
            judge
                .frames_below(&bad, expected + 0.1, Some(&[0]))
                .unwrap(),
            Some(vec![0])
        );
        assert!(!judge.assess(&bad).unwrap().passes());
        let repeated = judge.assess_steady(&bad).unwrap().unwrap();
        assert!(!repeated.passes());
        if let Verdict::Scored { mean, worst, .. } = repeated {
            assert!((mean - expected).abs() < 1e-9);
            assert!((worst - expected).abs() < 1e-9);
        } else {
            panic!("a perceptual shortfall must remain a scored probe");
        }
        assert!(judge.assess(&input).unwrap().passes());
        let once = accumulating(100, false);
        let source = Animation::decode(&once, DecodeLimits::default()).unwrap();
        let judge = Ssimulacra2Judge::new(&source, target).unwrap();
        assert!(judge
            .assess(&accumulating(100 + delta, false))
            .unwrap()
            .passes());
        assert!(judge.assess_steady(&once).unwrap().is_none());
    }

    #[test]
    fn online_sampling_matches_the_frozen_first_ruler_at_exact_boundaries_and_merges() {
        for alpha in [false, true] {
            let mut source = Animation::builder(17, 13).repeat(crate::Repeat::Infinite);
            let mut candidate = Animation::builder(17, 13).repeat(crate::Repeat::Infinite);
            for (group, delay) in [(0, 2), (0, 4), (1, 8), (2, 18)] {
                let pixels = (0..221)
                    .map(|i| {
                        if alpha && (i + group) % 7 == 0 {
                            Px::TRANSPARENT
                        } else {
                            Px::opaque((50 + (i % 8) * 12 + group * 9) as u8, 90, 160)
                        }
                    })
                    .collect::<Vec<_>>();
                let shown = pixels
                    .iter()
                    .map(|&p| {
                        if p.is_transparent() {
                            p
                        } else {
                            let [r, g, b] = p.to_rgb();
                            Px::opaque(r + 3, g + 2, b + 1)
                        }
                    })
                    .collect();
                source
                    .push_pixels(pixels, PlayedDelay::from_centiseconds(delay))
                    .unwrap();
                candidate
                    .push_pixels(shown, PlayedDelay::from_centiseconds(delay))
                    .unwrap();
            }
            let source = source.finish().unwrap();
            let candidate =
                crate::encode(&candidate.finish().unwrap(), &Options::new(Fidelity::Exact))
                    .unwrap()
                    .bytes;
            let judge = Ssimulacra2Judge::new(&source, 75.0).unwrap();
            let old = judge.frozen_first(&candidate).unwrap();
            let mut screen = Screen::new(17, 13);
            let new = judge
                .pass(
                    &candidate,
                    &mut screen,
                    Some(Reference::new(&source, false)),
                )
                .unwrap();
            assert_eq!(old, new);
            assert_eq!(new, judge.assess(&candidate).unwrap());
        }
    }

    #[test]
    fn identical_overlaps_keep_the_real_score_and_still_check_timing_and_repeat() {
        for (w, h) in [(8, 8), (17, 13), (64, 64)] {
            for alpha in [false, true] {
                let make = |repeat, extra_delay: u16| {
                    let mut builder = Animation::builder(w, h).repeat(repeat);
                    for (index, delay) in [2u16, 7, 31].into_iter().enumerate() {
                        let pixels = (0..usize::from(w) * usize::from(h))
                            .map(|p| {
                                if alpha && (p + index) % 7 == 0 {
                                    Px::TRANSPARENT
                                } else {
                                    let v = ((p + index * 3) % 16) as u8;
                                    Px::opaque(20 + v * 10, 90 + v * 3, 180 - v * 7)
                                }
                            })
                            .collect();
                        builder
                            .push_pixels(
                                pixels,
                                PlayedDelay::from_centiseconds(
                                    delay + if index == 2 { extra_delay } else { 0 },
                                ),
                            )
                            .unwrap();
                    }
                    builder.finish().unwrap()
                };
                let source = make(crate::Repeat::Infinite, 0);
                let exact = crate::encode(&source, &Options::new(Fidelity::Exact))
                    .unwrap()
                    .bytes;
                let judge = Ssimulacra2Judge::new(&source, 88.0).unwrap();
                // The frozen path computes every floor and the actual SSIMULACRA2
                // metric on both backgrounds, even for identical displayed data.
                let expected = judge.frozen_first(&exact).unwrap();
                assert!(matches!(
                    expected,
                    Verdict::Scored {
                        mean: 100.0,
                        worst: 100.0,
                        ..
                    }
                ));
                assert_eq!(judge.assess(&exact).unwrap(), expected);
                for wrong in [
                    make(crate::Repeat::Once, 0),
                    make(crate::Repeat::Infinite, 1),
                ] {
                    let bytes = crate::encode(&wrong, &Options::new(Fidelity::Exact))
                        .unwrap()
                        .bytes;
                    assert_eq!(
                        judge.assess(&bytes).unwrap(),
                        Verdict::Fail(FloorFailure::Structure)
                    );
                }
            }
        }
        let input = accumulating(100, true);
        let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
        assert!(!source.cycle().unwrap().closed);
        let judge = Ssimulacra2Judge::new(&source, 88.0).unwrap();
        assert_eq!(
            judge.assess(&input).unwrap(),
            judge.frozen_first(&input).unwrap()
        );
        assert!(matches!(
            judge.assess_steady(&input).unwrap(),
            Some(Verdict::Scored {
                mean: 100.0,
                worst: 100.0,
                ..
            })
        ));
    }

    #[test]
    fn unsampled_texture_damage_still_has_the_frozen_ssim_floor() {
        let source = (0..64)
            .map(|i| {
                let x = if i % 2 == 0 { 112 } else { 144 };
                Px::opaque(x, x, x)
            })
            .collect::<Vec<_>>();
        let shown = vec![Px::opaque(128, 128, 128); 64];
        let mut errors = Vec::new();
        assert_eq!(
            floor_failure(&source, &shown, 8, 8, &mut errors),
            Some(FloorFailure::Ssim)
        );
    }
    #[test]
    fn replayed_references_match_independent_three_iteration_playback() {
        let mut seed = 37u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..32 {
            let mut input = Vec::new();
            {
                let mut writer = gif::Encoder::new(
                    &mut input,
                    17,
                    13,
                    &[0, 0, 0, 210, 20, 30, 20, 110, 220, 23, 1, 9],
                )
                .unwrap();
                writer.set_repeat(gif::Repeat::Infinite).unwrap();
                for index in 0..5 {
                    let w = 2 + (next() % 16) as u16;
                    let h = 3 + (next() % 11) as u16;
                    let left = (next() % u32::from(18 - w)) as u16;
                    let top = (next() % u32::from(14 - h)) as u16;
                    let mut cells = (0..usize::from(w) * usize::from(h))
                        .map(|_| (next() % 4) as u8)
                        .collect::<Vec<_>>();
                    let interlaced = index % 2 == 0;
                    if interlaced {
                        cells = [(0, 8), (4, 8), (2, 4), (1, 2)]
                            .into_iter()
                            .flat_map(|(a, b)| (a..usize::from(h)).step_by(b))
                            .flat_map(|y| {
                                cells[y * usize::from(w)..(y + 1) * usize::from(w)]
                                    .iter()
                                    .copied()
                            })
                            .collect();
                    }
                    writer
                        .write_frame(&gif::Frame {
                            left,
                            top,
                            width: w,
                            height: h,
                            delay: [0, 1, 2, 7, 19][index],
                            transparent: Some((next() % 4) as u8),
                            dispose: [
                                gif::DisposalMethod::Keep,
                                gif::DisposalMethod::Background,
                                gif::DisposalMethod::Previous,
                            ][(next() % 3) as usize],
                            palette: (index % 2 == 1)
                                .then(|| vec![0, 0, 0, 90, 80, 70, 170, 160, 150, 7, 2, 11]),
                            interlaced,
                            buffer: std::borrow::Cow::Owned(cells),
                            ..Default::default()
                        })
                        .unwrap();
                }
            }
            let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
            let mut decoder = gif::DecodeOptions::new()
                .read_info(input.as_slice())
                .unwrap();
            let palette = decoder.global_palette().unwrap().to_vec();
            let mut packets = Vec::new();
            while let Some(frame) = decoder.read_next_frame().unwrap() {
                let mut frame = frame.clone();
                frame.interlaced = false;
                packets.push(frame);
            }
            let mut expanded = Vec::new();
            {
                let mut writer = gif::Encoder::new(&mut expanded, 17, 13, &palette).unwrap();
                for _ in 0..3 {
                    for frame in &packets {
                        writer.write_frame(frame).unwrap();
                    }
                }
            }
            let (_, frames, _) =
                zengif::decode_gif(&expanded, zengif::Limits::none(), &zengif::Unstoppable)
                    .unwrap();
            for cycle in 1..3 {
                let mut reference = Reference::new(&source, true);
                for k in 0..5 {
                    let actual = reference.at(k);
                    let expected = &frames[cycle * 5 + k].pixels;
                    assert!(actual.iter().zip(expected).all(|(a, b)| a.to_rgba()
                        == if b.a == 0 {
                            [0; 4]
                        } else {
                            [b.r, b.g, b.b, b.a]
                        }));
                }
            }
        }
    }
}
