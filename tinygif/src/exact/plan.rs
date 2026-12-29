//! Choosing how a frame ends by the bytes the choice really takes.
//!
//! `gif_lossless.rs` picked a disposal by a number that stands for "how much the next frame has
//! to draw" and kept Keep unless another disposal beat it by an eighth. That number does not
//! see the LZW stream, and on real files it ranks wrongly both ways (a disposal it rated a third
//! worse can be the smaller one). Here the legal disposals are priced by encoding.
//!
//! The alternatives for a frame are its legal disposals: Keep, Background, Previous (never under
//! `Compat::Conservative`, never on the first frame), each with the smallest rectangle that
//! works for it: the pixels that change, grown to cover the pixels the next frame needs cleared
//! when the disposal is Background. The disposal is deferred in the sense that matters: it is
//! chosen with the next frame in view, because it only changes the screen the next frame draws
//! on. (A larger rectangle for Keep or Previous is legal, since unchanged pixels are T, but it
//! was never cheaper by more than parser noise on the corpus; a larger one for Background clears
//! more than the frame needs and the next frame pays for it.)
//!
//! An alternative costs the bytes of the frame itself plus the bytes of the next frame drawn on
//! the screen the alternative leaves (that frame's rectangle is the smallest that works, its
//! disposal does not change its bytes). Two frames are enough to judge a disposal, which only
//! changes the next screen, and the next frame is stored again for real when its own turn comes.
//!
//! Encoding every alternative in full would multiply the work of the file by the number of
//! alternatives, so the choice has two passes. `estimate_frame` (one parse) prices all of them;
//! the best alternative that beats the rule of thumb's pick by more than the estimate's noise is
//! then encoded for real next to that pick, and the smaller of the two wins. The rule of thumb's
//! pick is the incumbent: a frame whose alternatives do not clearly win is stored exactly as
//! `gif_lossless.rs` would have stored it.
//!
//! What a pick does to frames beyond the next one (a Previous frame restores whatever the frame
//! before left) is not priced; `Run` in `mod.rs` follows the rule of thumb's lineage beside the
//! pick's until both leave the same screen and keeps the shorter, so a mispriced pick can cost
//! time but never bytes. Nothing here reads a clock, so the same input always gives the same
//! bytes.

use std::borrow::Cow;

use crate::animation::Px;
use crate::screen::Screen;
use crate::source::{Disposal, Rect};

use super::frame::{copy_encoded, encode_frame, estimate_frame, Encoded, FrameRequest, Scratch};
use super::geometry::{self, Ending};
use super::table::GlobalTable;
use super::Planner;

/// The ending a frame was stored with and the storage that was found for it.
pub(super) struct Chosen {
    pub encoded: Encoded,
    pub ending: Ending,
    /// When the pick replaced the rule of thumb's, the rule of thumb's, stored: the caller can
    /// keep following both and see which ends the file smaller.
    pub rule_of_thumb: Option<(Encoded, Ending)>,
}

/// An alternative is worth encoding for real when its estimate is smaller than the incumbent's
/// by more than `1/MARGIN_DIVISOR` of it plus `MARGIN_BYTES`: the estimate is within about a
/// percent of the real size, and the real encode of both is what the margin pays for.
const MARGIN_DIVISOR: usize = 2048;
const MARGIN_BYTES: usize = 1;

/// Stands for "the next frame cannot be stored on this screen": larger than any real size and
/// small enough to add without overflow.
const UNSTORABLE: usize = usize::MAX / 8;

/// What the planner carries from one frame to the next: the estimate of the frame about to be
/// chosen, already made while pricing the one before.
#[derive(Default)]
pub(super) struct Memory {
    carried: Option<Carried>,
    real: Option<CarriedReal>,
}

struct Carried {
    step: usize,
    storage: Storage,
    bytes: usize,
}

/// The full next-frame price can become that frame's own storage on the same screen. Keep only
/// compact streams; large ones should not increase Exact's working-set bound.
struct CarriedReal {
    step: usize,
    storage: Storage,
    encoded: Encoded,
}

const MAX_CARRIED_REAL_BYTES: usize = 1 << 20;

fn request_for<'a>(
    planner: &'a Planner<'a>,
    step: usize,
    screen: &'a [Px],
    ending: Ending,
    global: Option<&'a GlobalTable>,
) -> FrameRequest<'a> {
    FrameRequest {
        target: planner.target(step),
        screen,
        width: planner.width,
        rect: ending.rect,
        disposal: ending.disposal,
        delay: planner.steps[step].delay,
        force_t: ending.disposal == Disposal::Background
            || planner.cropped_first(step, ending.rect),
        global,
        compat: planner.settings.compat,
    }
}

/// How a price is made: in full, or as the estimate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Price {
    Estimate,
    Real,
}

/// What the screen is after a frame ends: the disposal, and for Background the rectangle it
/// clears (a larger one clears more). Keep and Previous leave the same screen whatever the
/// rectangle.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Aftermath {
    disposal: Disposal,
    cleared: Option<Rect>,
}

impl Aftermath {
    fn of(ending: Ending) -> Self {
        Aftermath {
            disposal: ending.disposal,
            cleared: (ending.disposal == Disposal::Background).then_some(ending.rect),
        }
    }
}

/// What decides the bytes of a frame besides the screen it draws on: its rectangle, and whether
/// it carries a transparent index because it is disposed to Background.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Storage {
    rect: Rect,
    background: bool,
}

impl Storage {
    fn of(ending: Ending) -> Self {
        Storage {
            rect: ending.rect,
            background: ending.disposal == Disposal::Background,
        }
    }
}

/// Prices memoised during the choice of one frame.
struct Prices {
    price: Price,
    own: Vec<(Storage, Option<usize>)>,
    /// The frames a real price encoded, to use the winner without encoding it again.
    kept: Vec<(Storage, Encoded)>,
    /// The next frame on the screen an ending leaves: how it was stored, and its bytes.
    after: Vec<After>,
}

struct After {
    aftermath: Aftermath,
    storage: Storage,
    bytes: usize,
    encoded: Option<Encoded>,
}

impl Prices {
    fn new(price: Price) -> Self {
        Prices {
            price,
            own: Vec::new(),
            kept: Vec::new(),
            after: Vec::new(),
        }
    }

    /// The frame a real price encoded for `ending`, if it did; the disposal is the ending's.
    /// Endings that differ only in disposal share one encode, hence the copy.
    fn get(&self, ending: Ending) -> Option<Encoded> {
        let key = Storage::of(ending);
        let (_, kept) = self.kept.iter().find(|(k, _)| *k == key)?;
        let mut encoded = copy_encoded(kept);
        encoded.frame.disposal = ending.disposal;
        Some(encoded)
    }

    /// Bytes of the frame itself stored as `ending` says.
    fn own(
        &mut self,
        planner: &Planner<'_>,
        step: usize,
        screen: &Screen,
        ending: Ending,
        global: Option<&GlobalTable>,
        scratch: &mut Scratch,
    ) -> Option<usize> {
        let key = Storage::of(ending);
        if let Some((_, bytes)) = self.own.iter().find(|(k, _)| *k == key) {
            return *bytes;
        }
        let request = request_for(planner, step, screen.canvas(), ending, global);
        let bytes = match self.price {
            Price::Estimate => estimate_frame(&request, scratch),
            Price::Real => encode_frame(&request, scratch).ok().map(|encoded| {
                let wire = encoded.wire;
                self.kept.push((key, encoded));
                wire
            }),
        };
        self.own.push((key, bytes));
        bytes
    }

    /// Bytes of the next frame on the screen `ending` leaves.
    fn next(
        &mut self,
        planner: &Planner<'_>,
        step: usize,
        screen: &Screen,
        ending: Ending,
        global: Option<&GlobalTable>,
        scratch: &mut Scratch,
    ) -> usize {
        let key = Aftermath::of(ending);
        if let Some(after) = self.after.iter().find(|after| after.aftermath == key) {
            return after.bytes;
        }
        let following = step + 1;
        let (stored, bytes, encoded) = if following >= planner.steps.len() {
            (Storage::of(ending), 0, None)
        } else {
            // The screen the ending leaves, without composing a `Screen`: Keep leaves the
            // target (the rectangle covers every change), Previous the screen before the frame,
            // Background the target with the rectangle cleared.
            let target = planner.target(step);
            let left: Cow<'_, [Px]> = match ending.disposal {
                Disposal::Keep => Cow::Borrowed(target),
                Disposal::Previous => Cow::Borrowed(screen.canvas()),
                Disposal::Background => {
                    let mut canvas = target.to_vec();
                    for y in ending.rect.rows() {
                        let row = y * planner.width;
                        canvas[row + ending.rect.left()..row + ending.rect.right()]
                            .fill(Px::TRANSPARENT);
                    }
                    Cow::Owned(canvas)
                }
            };
            let plain = geometry::plain_ending(
                &left,
                planner.target(following),
                planner.next(following).filter(|_| planner.allow_background),
                planner.width,
            );
            let request = request_for(planner, following, &left, plain, global);
            let (bytes, encoded) = match self.price {
                Price::Estimate => (estimate_frame(&request, scratch), None),
                Price::Real => match encode_frame(&request, scratch) {
                    Ok(encoded) => {
                        let wire = encoded.wire;
                        let keep =
                            (encoded.frame.data.len() <= MAX_CARRIED_REAL_BYTES).then_some(encoded);
                        (Some(wire), keep)
                    }
                    Err(_) => (None, None),
                },
            };
            (Storage::of(plain), bytes.unwrap_or(UNSTORABLE), encoded)
        };
        self.after.push(After {
            aftermath: key,
            storage: stored,
            bytes,
            encoded,
        });
        bytes
    }

    fn total(
        &mut self,
        planner: &Planner<'_>,
        step: usize,
        screen: &Screen,
        ending: Ending,
        global: Option<&GlobalTable>,
        scratch: &mut Scratch,
    ) -> Option<usize> {
        let own = self.own(planner, step, screen, ending, global, scratch)?;
        Some(own + self.next(planner, step, screen, ending, global, scratch))
    }
}

/// The ending and storage of frame `step`, drawn on `screen`; None when none of the
/// alternatives can be stored (then `stuck` has the most colours one of them needed).
///
/// With `priced` false the endings are only those `gif_lossless.rs` would try, in its order, and
/// the first that can be stored is used.
#[allow(clippy::too_many_arguments)]
pub(super) fn choose(
    planner: &Planner<'_>,
    step: usize,
    screen: &Screen,
    global: Option<&GlobalTable>,
    scratch: &mut Scratch,
    memory: &mut Memory,
    priced: bool,
    stuck: &mut u32,
) -> Option<Chosen> {
    let started = crate::clock::Instant::now();
    let legal = planner.legal(step, screen);
    let mut options = geometry::rule_of_thumb(&legal);
    if priced {
        // The rule of thumb drops the legal endings it rates worse; the price may disagree.
        for &ending in &legal {
            if !options.iter().any(|o| o.disposal == ending.disposal) {
                options.push(ending);
            }
        }
    }
    let incumbent = *options.first()?;
    let carried = memory.carried.take().filter(|c| c.step == step);
    let carried_real = memory.real.take().filter(|c| c.step == step);
    #[cfg(test)]
    let carried_real = carried_real.filter(|_| !planner.settings.no_real_reuse);
    #[cfg(test)]
    let reused_storage = carried_real.as_ref().map(|c| c.storage);

    // Pass 1: the estimate of every alternative; the best one that beats the incumbent's by
    // more than the estimate's noise is the challenger.
    let mut challenger: Option<Ending> = None;
    let mut estimates = Prices::new(Price::Estimate);
    if priced && options.len() > 1 {
        if let Some(carried) = carried {
            estimates.own.push((carried.storage, Some(carried.bytes)));
        }
        let reference = estimates.total(planner, step, screen, incumbent, global, scratch);
        let mut best: Option<usize> = None;
        for &ending in &options[1..] {
            let Some(estimate) = estimates.total(planner, step, screen, ending, global, scratch)
            else {
                continue;
            };
            let beats = match reference {
                Some(reference) => estimate + reference / MARGIN_DIVISOR + MARGIN_BYTES < reference,
                None => true,
            };
            if beats && best.is_none_or(|b| estimate < b) {
                best = Some(estimate);
                challenger = Some(ending);
            }
        }
    }
    let estimate_done = started.elapsed();

    // Pass 2: the incumbent and the challenger encoded for real, each with the next frame on
    // the screen it leaves. The challenger replaces the incumbent only if it takes fewer bytes.
    let mut real = Prices::new(Price::Real);
    if let Some(carried) = carried_real {
        real.own.push((carried.storage, Some(carried.encoded.wire)));
        real.kept.push((carried.storage, carried.encoded));
    }
    let mut order: Vec<Ending> = vec![incumbent];
    let mut replaced = false;
    if let Some(challenger) = challenger {
        let held = real.total(planner, step, screen, incumbent, global, scratch);
        let found = real.total(planner, step, screen, challenger, global, scratch);
        match (held, found) {
            (Some(held), Some(found)) if found < held => {
                order.insert(0, challenger);
                replaced = true;
            }
            (None, Some(_)) => order.insert(0, challenger),
            _ => order.push(challenger),
        }
    }
    // The other endings stay as fallbacks, in the rule of thumb's order.
    for &ending in &options[1..] {
        if !order
            .iter()
            .any(|o| o.disposal == ending.disposal && o.rect == ending.rect)
        {
            order.push(ending);
        }
    }
    let real_done = started.elapsed();
    if planner.trace {
        eprintln!(
            "exact choose step {step}: estimate={}us real={}us options={} challenger={}",
            estimate_done.as_micros(),
            (real_done - estimate_done).as_micros(),
            options.len(),
            challenger.is_some()
        );
    }
    for ending in order {
        let encoded = match real.get(ending) {
            Some(encoded) => encoded,
            None => {
                let request = request_for(planner, step, screen.canvas(), ending, global);
                match encode_frame(&request, scratch) {
                    Ok(encoded) => encoded,
                    Err(infeasible) => {
                        *stuck = (*stuck).max(infeasible.colours);
                        continue;
                    }
                }
            }
        };
        #[cfg(test)]
        if reused_storage == Some(Storage::of(ending)) {
            planner
                .settings
                .real_reuses
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // What pass 1 priced for the next frame on the screen this ending leaves is that
        // frame's estimate, ready for its own turn.
        let wanted = Aftermath::of(ending);
        memory.carried = estimates
            .after
            .iter()
            .find(|after| after.aftermath == wanted && after.bytes != UNSTORABLE)
            .map(|after| Carried {
                step: step + 1,
                storage: after.storage,
                bytes: after.bytes,
            });
        // `next` priced the following frame on precisely the screen this chosen ending leaves.
        // If its storage key is selected next time, the byte stream needs no second LZW parse.
        memory.real = real
            .after
            .iter_mut()
            .find(|after| after.aftermath == wanted)
            .and_then(|after| {
                let encoded = after.encoded.take()?;
                (encoded.frame.data.len() <= MAX_CARRIED_REAL_BYTES).then_some(CarriedReal {
                    step: step + 1,
                    storage: after.storage,
                    encoded,
                })
            });
        let rule_of_thumb = if replaced {
            real.get(incumbent).map(|encoded| (encoded, incumbent))
        } else {
            None
        };
        return Some(Chosen {
            encoded,
            ending,
            rule_of_thumb,
        });
    }
    None
}
