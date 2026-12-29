//! Reprice finalized wire frames without changing the RD simulation.
//!
//! Change a previous ending, then repair the current picture losslessly. Its
//! original ending must leave the original next canvas, so each accepted pair
//! reconverges before any later frame. The pending RD frame is never touched.

use crate::animation::{Animation, Px, Repeat};
use crate::exact::{self, FrameRepair, RepairRequest};
use crate::source::{Disposal, Rect};
use crate::write::OutFrame;
use crate::{Compat, Effort, Stop};

/// Five canvases plus Exact's region books, cells, code streams and dictionary.
pub(crate) fn workspace_bytes(pixels: u64) -> u64 {
    pixels.saturating_mul(96).saturating_add(5 << 20)
}

pub(crate) fn workspace_count(pixels: u64, frames: u64) -> u64 {
    if !cfg!(feature = "parallel") {
        1
    } else if pixels <= 40_000 && pixels.saturating_mul(frames) <= 100_000 {
        6
    } else if crate::search::indexed_palette_shape(pixels, frames) {
        4
    } else {
        3
    }
}

pub(crate) struct Planner {
    width: usize,
    effort: Effort,
    before: Vec<Px>,
    shown: Vec<Px>,
    after: Vec<Px>,
    pending: Vec<Px>,
    background: Vec<Px>,
    // A false flag denotes dependence on that pixel of the loop's initial canvas.
    guard_loops: bool,
    before_known: Vec<bool>,
    shown_known: Vec<bool>,
    after_known: Vec<bool>,
    pending_known: Vec<bool>,
    background_known: Vec<bool>,
    colours: Vec<[u8; 3]>,
    encoder: Option<FrameRepair>,
    global_used: bool,
    trials: usize,
    saved: usize,
    trace: bool,
}

impl Planner {
    pub(crate) fn new(source: &Animation, colours: &[[u8; 3]], effort: Effort) -> Self {
        let first = source.frame(0).expect("first frame").0;
        let last = source
            .frame(source.frame_count() - 1)
            .expect("last frame")
            .0;
        let guard_loops = !matches!(source.repeat(), Repeat::Once | Repeat::Times(0))
            && first
                .iter()
                .zip(last)
                .any(|(a, b)| a.is_transparent() && !b.is_transparent());
        Self {
            width: usize::from(source.canvas().0),
            effort,
            before: Vec::new(),
            shown: Vec::new(),
            after: Vec::new(),
            pending: Vec::new(),
            background: Vec::new(),
            guard_loops,
            before_known: Vec::new(),
            shown_known: Vec::new(),
            after_known: if guard_loops {
                last.iter().map(|px| px.is_transparent()).collect()
            } else {
                Vec::new()
            },
            pending_known: Vec::new(),
            background_known: Vec::new(),
            colours: colours.to_vec(),
            encoder: None,
            global_used: false,
            trials: 0,
            saved: 0,
            trace: std::env::var_os("TINYGIF_TRACE_DISPOSAL").is_some(),
        }
    }

    /// A new emitted frame freezes the preceding frame's hold delay and ending.
    pub(crate) fn observe(
        &mut self,
        frames: &mut [OutFrame],
        words: &[u32],
        compat: Compat,
        stop: Option<&dyn Stop>,
    ) {
        if frames.len() >= 2 {
            self.finalize(frames, frames.len() - 2, compat, stop);
        }
        if self.guard_loops {
            self.pending_known.clear();
            self.pending_known.extend(
                words
                    .iter()
                    .enumerate()
                    .map(|(p, &word)| word != 0 || self.after_known[p]),
            );
        }
        self.pending.clear();
        self.pending.extend(words.iter().map(|&word| {
            if word == 0 {
                Px::TRANSPARENT
            } else {
                let [r, g, b, _] = word.to_le_bytes();
                Px::opaque(r, g, b)
            }
        }));
    }

    pub(crate) fn finish(
        &mut self,
        frames: &mut [OutFrame],
        compat: Compat,
        stop: Option<&dyn Stop>,
    ) {
        if !frames.is_empty() {
            self.finalize(frames, frames.len() - 1, compat, stop);
        }
        if self.trace {
            eprintln!(
                "disposal pairs: trials={} saved={}",
                self.trials, self.saved
            );
        }
    }

    fn finalize(
        &mut self,
        frames: &mut [OutFrame],
        at: usize,
        compat: Compat,
        stop: Option<&dyn Stop>,
    ) {
        self.after.resize(self.pending.len(), Px::TRANSPARENT);
        let target = &self.pending;
        let mut best: Option<(Disposal, OutFrame)> = None;
        let mut best_wire = frames[at].wire_len();
        if at > 0 && !stop.is_some_and(|stop| stop.should_stop()) {
            let original = &frames[at];
            let previous = &frames[at - 1];
            if let Some((base_rect, base_changed)) =
                exact::repair_bounds(target, &self.after, self.width)
            {
                for ending in [Disposal::Keep, Disposal::Background, Disposal::Previous] {
                    if stop.is_some_and(|stop| stop.should_stop()) {
                        break;
                    }
                    if ending == previous.disposal
                        || (ending == Disposal::Previous
                            && (at == 1 || compat == Compat::Conservative))
                        || (ending == Disposal::Background && previous.transparent.is_none())
                        // Clearing a kept picture only adds required draws. Normal's
                        // count/area proxy cannot accept this superset of its baseline.
                        || (ending == Disposal::Background
                            && previous.disposal == Disposal::Keep
                            && self.effort != Effort::Max)
                    {
                        continue;
                    }
                    let incoming = match ending {
                        Disposal::Keep => &self.shown,
                        Disposal::Previous => &self.before,
                        Disposal::Background => {
                            self.background.clone_from(&self.shown);
                            clear(&mut self.background, previous.rect, self.width);
                            if self.guard_loops {
                                self.background_known.clone_from(&self.shown_known);
                                define_clear(&mut self.background_known, previous.rect, self.width);
                            }
                            &self.background
                        }
                    };
                    if incoming == &self.after {
                        continue;
                    }
                    if self.guard_loops {
                        let known = match ending {
                            Disposal::Keep => &self.shown_known,
                            Disposal::Previous => &self.before_known,
                            Disposal::Background => &self.background_known,
                        };
                        // A transparent symbol cannot turn an initial-canvas dependency
                        // into a definite transparent pixel, or the reverse.
                        if target
                            .iter()
                            .zip(known)
                            .zip(&self.pending_known)
                            .any(|((px, a), b)| px.is_transparent() && a != b)
                        {
                            continue;
                        }
                    }
                    let Some((draw, changed)) = exact::repair_bounds(target, incoming, self.width)
                    else {
                        continue;
                    };
                    if self.effort != Effort::Max
                        && changed.saturating_mul(8) >= base_changed.saturating_mul(7)
                        && draw.area().saturating_mul(8) >= base_rect.area().saturating_mul(7)
                    {
                        continue;
                    }
                    let rect = if original.disposal == Disposal::Background {
                        // Growing this rectangle around a new opaque draw would clear an
                        // extra opaque pixel. With no draw, retain the original rectangle.
                        if changed > 0 && !contains(original.rect, draw) {
                            continue;
                        }
                        original.rect
                    } else {
                        draw
                    };
                    self.trials += 1;
                    let encoder = self
                        .encoder
                        .get_or_insert_with(|| FrameRepair::new(&self.colours));
                    let Some(frame) = encoder.encode(RepairRequest {
                        target,
                        screen: incoming,
                        width: self.width,
                        rect,
                        original,
                        allow_global: self.global_used || original.local.is_none(),
                        compat,
                        stop,
                    }) else {
                        continue;
                    };
                    let wire = frame.wire_len();
                    if wire < best_wire {
                        best_wire = wire;
                        best = Some((ending, frame));
                    }
                }
            }
        }
        if let Some((ending, frame)) = best {
            self.saved += frames[at].wire_len() - frame.wire_len();
            self.after.clone_from(match ending {
                Disposal::Keep => &self.shown,
                Disposal::Previous => &self.before,
                Disposal::Background => &self.background,
            });
            if self.guard_loops {
                self.after_known.clone_from(match ending {
                    Disposal::Keep => &self.shown_known,
                    Disposal::Previous => &self.before_known,
                    Disposal::Background => &self.background_known,
                });
            }
            frames[at - 1].disposal = ending;
            frames[at] = frame;
        }
        // Preserve the actual optimized incoming canvas for a later Previous.
        std::mem::swap(&mut self.before, &mut self.after);
        std::mem::swap(&mut self.shown, &mut self.pending);
        self.after.clone_from(&self.shown);
        if self.guard_loops {
            std::mem::swap(&mut self.before_known, &mut self.after_known);
            std::mem::swap(&mut self.shown_known, &mut self.pending_known);
            self.after_known.clone_from(&self.shown_known);
        }
        match frames[at].disposal {
            Disposal::Keep => {}
            Disposal::Background => {
                clear(&mut self.after, frames[at].rect, self.width);
                if self.guard_loops {
                    define_clear(&mut self.after_known, frames[at].rect, self.width);
                }
            }
            Disposal::Previous => unreachable!("a repair keeps the current ending"),
        }
        self.global_used |= frames[at].local.is_none();
    }
}

fn clear(canvas: &mut [Px], rect: Rect, width: usize) {
    for y in rect.rows() {
        canvas[y * width + rect.left()..y * width + rect.right()].fill(Px::TRANSPARENT);
    }
}

fn contains(outer: Rect, inner: Rect) -> bool {
    outer.left() <= inner.left()
        && outer.top() <= inner.top()
        && outer.right() >= inner.right()
        && outer.bottom() >= inner.bottom()
}

fn define_clear(known: &mut [bool], rect: Rect, width: usize) {
    for y in rect.rows() {
        known[y * width + rect.left()..y * width + rect.right()].fill(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearing_a_kept_canvas_never_improves_the_normal_repair_proxy() {
        let red = Px::opaque(200, 20, 30);
        let blue = Px::opaque(20, 40, 200);
        let t = Px::TRANSPARENT;
        // Every drawable pair over transparency and two opaque colours.
        let pairs = [
            (t, t),
            (t, red),
            (t, blue),
            (red, red),
            (blue, blue),
            (red, blue),
            (blue, red),
        ];
        let mut checked = 0;
        for mut code in 0..7usize.pow(4) {
            let mut shown = [t; 4];
            let mut target = [t; 4];
            for p in 0..4 {
                (shown[p], target[p]) = pairs[code % 7];
                code /= 7;
            }
            let (base, base_changed) = exact::repair_bounds(&target, &shown, 2).unwrap();
            for y in 0..2 {
                for x in 0..2 {
                    for h in 1..=2 - y {
                        for w in 1..=2 - x {
                            let mut background = shown;
                            clear(&mut background, Rect { x, y, w, h }, 2);
                            let (draw, changed) =
                                exact::repair_bounds(&target, &background, 2).unwrap();
                            // Original differences survive; clearing can only add draws.
                            for p in 0..4 {
                                if target[p] != shown[p] {
                                    assert_ne!(target[p], background[p]);
                                }
                            }
                            assert!(changed >= base_changed);
                            assert!(draw.area() >= base.area());
                            assert!(
                                changed * 8 >= base_changed * 7
                                    && draw.area() * 8 >= base.area() * 7
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 21_609);
    }
}
