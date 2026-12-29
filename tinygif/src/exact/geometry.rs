//! Where frames differ: rectangles of change, the pixels only a disposal can clear, and the
//! disposal choice that looks one frame ahead (the planning of `gif_lossless.rs`, on `Screen`).

use crate::animation::Px;
use crate::screen::Screen;
use crate::source::{Disposal, Rect};

/// The smallest rectangle around the points it has seen.
#[derive(Default)]
pub(super) struct Bounds(Option<Rect>);

impl Bounds {
    /// Takes in the pixels `first..=last` of row `y`.
    fn add_span(&mut self, y: usize, first: usize, last: usize) {
        let span = Rect {
            x: first as u16,
            y: y as u16,
            w: (last + 1 - first) as u16,
            h: 1,
        };
        self.0 = Some(self.0.map_or(span, |bounds| bounds.union(span)));
    }

    pub(super) fn rect(&self) -> Option<Rect> {
        self.0
    }
}

/// What drawing `target` over `canvas` changes: the bounds of the pixels that differ, how many
/// there are, and whether every one of them can be drawn. A pixel that turns transparent cannot.
pub(super) struct Difference {
    pub bounds: Bounds,
    pub changed: usize,
    pub drawable: bool,
}

pub(super) fn difference(target: &[Px], canvas: &[Px], width: usize) -> Difference {
    let mut difference = Difference {
        bounds: Bounds::default(),
        changed: 0,
        drawable: true,
    };
    for (y, (target_row, canvas_row)) in target
        .chunks_exact(width)
        .zip(canvas.chunks_exact(width))
        .enumerate()
    {
        if target_row == canvas_row {
            continue;
        }
        let (mut first, mut last, mut changed) = (usize::MAX, 0, 0);
        for (x, (&pixel, &before)) in target_row.iter().zip(canvas_row).enumerate() {
            if pixel != before {
                first = first.min(x);
                last = x;
                changed += 1;
                difference.drawable &= !pixel.is_transparent();
            }
        }
        difference.bounds.add_span(y, first, last);
        difference.changed += changed;
    }
    difference
}

/// The pixels that are opaque in `target` and transparent in `next`: only a disposal can clear
/// them.
pub(super) fn pixels_to_clear(target: &[Px], next: &[Px], width: usize) -> Bounds {
    let mut bounds = Bounds::default();
    for (y, (target_row, next_row)) in target
        .chunks_exact(width)
        .zip(next.chunks_exact(width))
        .enumerate()
    {
        if target_row == next_row {
            continue;
        }
        let clears =
            |(&pixel, &after): (&Px, &Px)| !pixel.is_transparent() && after.is_transparent();
        let mut pairs = target_row.iter().zip(next_row);
        if let Some(first) = pairs.clone().position(clears) {
            let last = pairs.rposition(clears).unwrap_or(first);
            bounds.add_span(y, first, last);
        }
    }
    bounds
}

/// What the next frame costs to store on top of a canvas, as a number to compare: the pixels it
/// must draw weigh far more than the rectangle that holds them, whose unchanged pixels are
/// transparent runs. None when it cannot be drawn at all.
pub(super) fn store_cost(next: &[Px], canvas: &[Px], width: usize) -> Option<u64> {
    let difference = difference(next, canvas, width);
    difference.drawable.then(|| {
        64 * difference.changed as u64
            + difference
                .bounds
                .rect()
                .map_or(0, |rect| rect.area() as u64)
    })
}

/// One way to end a frame: its disposal, the rectangle it must be stored in, and the screen
/// that leaves behind.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ending {
    pub disposal: Disposal,
    pub rect: Rect,
    /// What the next frame costs to store after this ending; None when it cannot be drawn.
    pub next_cost: Option<u64>,
}

/// Every disposal that can end the frame that draws `target` over `screen` before `next`, with
/// the smallest rectangle that works for it, Keep first. Keep is absent when the next frame has
/// pixels only a disposal can clear. Without a next frame the one ending is Keep.
///
/// `target` must be drawable over `screen`. The result is never empty: with transparency in the
/// animation Background always clears what must go (the rectangle covers it), and without any
/// the next frame has nothing to clear and Keep works. A false `allow_background`
/// means the animation is opaque.
pub(super) fn legal_endings(
    screen: &Screen,
    target: &[Px],
    next: Option<&[Px]>,
    width: usize,
    allow_background: bool,
    allow_previous: bool,
) -> Vec<Ending> {
    let changed = difference(target, screen.canvas(), width).bounds.rect();
    let one_pixel = Rect {
        x: 0,
        y: 0,
        w: 1,
        h: 1,
    };
    let Some(next) = next else {
        return vec![Ending {
            disposal: Disposal::Keep,
            rect: changed.unwrap_or(one_pixel),
            next_cost: Some(0),
        }];
    };
    let to_clear = allow_background
        .then(|| pixels_to_clear(target, next, width).rect())
        .flatten();
    // A frame that changes nothing is one pixel.
    let rect = [changed, to_clear]
        .into_iter()
        .flatten()
        .reduce(Rect::union)
        .unwrap_or(one_pixel);

    let mut result = Vec::with_capacity(3);
    // Keep cannot show the next frame when something is left that only a disposal can clear.
    if let Some(cost) = store_cost(next, target, width) {
        result.push(Ending {
            disposal: Disposal::Keep,
            rect,
            next_cost: Some(cost),
        });
    }
    if allow_background {
        let mut after = screen.clone();
        after.apply_ending(rect, target, Disposal::Background);
        if let Some(cost) = store_cost(next, after.canvas(), width) {
            result.push(Ending {
                disposal: Disposal::Background,
                rect,
                next_cost: Some(cost),
            });
        }
    }
    if allow_previous {
        if let Some(cost) = store_cost(next, screen.canvas(), width) {
            result.push(Ending {
                disposal: Disposal::Previous,
                rect,
                next_cost: Some(cost),
            });
        }
    }
    result
}

/// The endings in the order `gif_lossless.rs` would have tried them: Keep is the default, the
/// one every decoder agrees on, so another disposal has to leave the next frame at least an
/// eighth cheaper, unless Keep cannot show the next frame at all.
pub(super) fn rule_of_thumb(legal: &[Ending]) -> Vec<Ending> {
    let keep = legal.iter().find(|e| e.disposal == Disposal::Keep);
    let mut others: Vec<Ending> = legal
        .iter()
        .filter(|e| e.disposal != Disposal::Keep)
        .copied()
        .collect();
    others.sort_by_key(|ending| ending.next_cost);
    let mut result = Vec::with_capacity(3);
    match keep {
        Some(keep) => {
            let keep_cost = keep.next_cost.expect("legal endings have a cost");
            result.extend(others.into_iter().filter(|ending| {
                ending
                    .next_cost
                    .is_some_and(|cost| cost * 8 < keep_cost * 7)
            }));
            result.push(*keep);
        }
        None => result.extend(others),
    }
    result
}

/// The ending a price of the frame that draws `target` over `canvas` assumes: the smallest
/// rectangle the frame needs, and Keep unless the next frame has pixels only a disposal can
/// clear, then Background. Its bytes are the frame's own whichever disposal it ends up with
/// (a Background frame also carries a transparent index, which the price accounts for).
pub(super) fn plain_ending(
    canvas: &[Px],
    target: &[Px],
    next: Option<&[Px]>,
    width: usize,
) -> Ending {
    let one_pixel = Rect {
        x: 0,
        y: 0,
        w: 1,
        h: 1,
    };
    let changed = difference(target, canvas, width).bounds.rect();
    let to_clear = next.and_then(|next| pixels_to_clear(target, next, width).rect());
    Ending {
        disposal: if to_clear.is_some() {
            Disposal::Background
        } else {
            Disposal::Keep
        },
        rect: [changed, to_clear]
            .into_iter()
            .flatten()
            .reduce(Rect::union)
            .unwrap_or(one_pixel),
        next_cost: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endings(
        screen: &Screen,
        target: &[Px],
        next: Option<&[Px]>,
        width: usize,
        allow_background: bool,
        allow_previous: bool,
    ) -> Vec<Ending> {
        rule_of_thumb(&legal_endings(
            screen,
            target,
            next,
            width,
            allow_background,
            allow_previous,
        ))
    }

    const A: Px = Px::opaque(1, 2, 3);
    const B: Px = Px::opaque(9, 9, 9);
    const T: Px = Px::TRANSPARENT;

    #[test]
    fn difference_bounds_and_drawability() {
        let canvas = [A, A, A, A, A, A];
        let target = [A, B, A, A, A, B];
        let diff = difference(&target, &canvas, 3);
        assert_eq!(diff.changed, 2);
        assert!(diff.drawable);
        assert_eq!(
            diff.bounds.rect(),
            Some(Rect {
                x: 1,
                y: 0,
                w: 2,
                h: 2
            })
        );
        let gone = [A, T, A, A, A, A];
        assert!(!difference(&gone, &canvas, 3).drawable);
    }

    #[test]
    fn clearing_pixels_are_opaque_then_transparent() {
        let target = [A, A, B, B];
        let next = [A, T, B, T];
        let rect = pixels_to_clear(&target, &next, 2).rect().unwrap();
        assert_eq!(
            rect,
            Rect {
                x: 1,
                y: 0,
                w: 1,
                h: 2
            }
        );
        assert!(pixels_to_clear(&next, &target, 2).rect().is_none());
    }

    #[test]
    fn keep_cannot_clear_so_background_is_chosen() {
        let screen = Screen::new(2, 1);
        let target = [A, A];
        let next = [T, A];
        let endings = endings(&screen, &target, Some(&next), 2, true, false);
        assert_eq!(endings.len(), 1);
        assert_eq!(endings[0].disposal, Disposal::Background);
    }

    #[test]
    fn previous_wins_when_the_next_frame_returns_to_the_old_canvas() {
        // Frame 0 is the background, frame 1 a large sprite, frame 2 the background again.
        let mut screen = Screen::new(4, 1);
        let frame0 = [A, A, A, A];
        screen.apply_ending(Rect::full(4, 1), &frame0, Disposal::Keep);
        let sprite = [B, B, B, B];
        let endings = endings(&screen, &sprite, Some(&frame0), 4, true, true);
        assert_eq!(endings[0].disposal, Disposal::Previous);
        assert_eq!(endings.last().unwrap().disposal, Disposal::Keep);
    }

    #[test]
    fn the_rule_of_thumb_drops_endings_that_are_legal_but_rated_worse() {
        // The next frame is the screen with one pixel changed; Previous would put back a screen
        // that differs in more, so the rule of thumb keeps only Keep, but Previous is legal.
        let mut screen = Screen::new(4, 1);
        screen.apply_ending(Rect::full(4, 1), &[A, A, A, A], Disposal::Keep);
        let sprite = [A, B, B, A];
        let next = [A, B, A, A];
        let legal = legal_endings(&screen, &sprite, Some(&next), 4, false, true);
        let disposals: Vec<Disposal> = legal.iter().map(|e| e.disposal).collect();
        assert_eq!(disposals, [Disposal::Keep, Disposal::Previous]);
        let thumb = rule_of_thumb(&legal);
        assert_eq!(thumb.len(), 1);
        assert_eq!(thumb[0].disposal, Disposal::Keep);
    }

    #[test]
    fn a_price_assumes_keep_unless_the_next_frame_needs_a_clear() {
        let canvas = [A, A, A, A];
        let target = [A, B, B, A];
        let keep = plain_ending(&canvas, &target, Some(&[A, B, A, A]), 4);
        assert_eq!(keep.disposal, Disposal::Keep);
        assert_eq!(
            keep.rect,
            Rect {
                x: 1,
                y: 0,
                w: 2,
                h: 1
            }
        );
        // Pixel 2 turns transparent in the next frame: only Background clears it.
        let clears = plain_ending(&canvas, &target, Some(&[A, B, T, A]), 4);
        assert_eq!(clears.disposal, Disposal::Background);
        assert_eq!(clears.rect, keep.rect);
        // The last frame has nothing to clear; a frame that changes nothing is one pixel.
        let last = plain_ending(&canvas, &canvas, None, 4);
        assert_eq!(last.disposal, Disposal::Keep);
        assert_eq!(last.rect.area(), 1);
    }
}
