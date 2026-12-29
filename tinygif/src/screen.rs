//! The compositor: what a viewer has on screen after each frame is drawn and disposed of.
//!
//! The canvas starts transparent. A frame's pixel drawn with the transparent index, or with an
//! index past its table, leaves the canvas as it was. After a frame has been shown, disposal
//! Keep leaves the canvas alone, Background makes the frame's rectangle transparent, and
//! Previous puts back what the rectangle held before the frame drew. Rectangles are clipped to
//! the canvas.
//!
//! Decode and the encoder both compose with this, so it is never the judge of correctness: the
//! disposal rules above are checked against decoders that do not share this code (the tests
//! use zengif and the ImageIO check in Tinyto).

use crate::animation::Px;
use crate::source::{Disposal, Rect};

#[derive(Clone)]
pub(crate) struct Screen {
    width: usize,
    height: usize,
    canvas: Box<[Px]>,
    /// What the rectangle of the last drawn frame held before it was drawn, for Previous.
    saved: Vec<Px>,
    saved_rect: Option<Rect>,
}

impl Screen {
    #[cfg(feature = "judge")]
    pub(crate) fn from_canvas(width: u16, height: u16, canvas: Box<[Px]>) -> Self {
        debug_assert_eq!(canvas.len(), usize::from(width) * usize::from(height));
        Self {
            width: usize::from(width),
            height: usize::from(height),
            canvas,
            saved: Vec::new(),
            saved_rect: None,
        }
    }
    pub(crate) fn new(width: u16, height: u16) -> Screen {
        Screen {
            width: usize::from(width),
            height: usize::from(height),
            canvas: vec![Px::TRANSPARENT; usize::from(width) * usize::from(height)].into(),
            saved: Vec::new(),
            saved_rect: None,
        }
    }

    pub(crate) fn canvas(&self) -> &[Px] {
        &self.canvas
    }

    fn clip(&self, rect: Rect) -> Option<Rect> {
        rect.clipped(self.width as u16, self.height as u16)
    }

    /// Remembers the rectangle's content before a frame draws over it.
    fn save(&mut self, rect: Rect) {
        self.saved.clear();
        for y in rect.rows() {
            let row = y * self.width;
            self.saved
                .extend_from_slice(&self.canvas[row + rect.left()..row + rect.right()]);
        }
        self.saved_rect = Some(rect);
    }

    /// Draws `indices` (row order, `rect.w` per row) with `table`. T pixels and indices past
    /// the table leave the screen as it is. Only Previous needs a restore buffer.
    pub(crate) fn draw(
        &mut self,
        rect: Rect,
        indices: &[u8],
        table: &[[u8; 3]],
        t: Option<u8>,
        disposal: Disposal,
    ) {
        self.saved_rect = None;
        let Some(clipped) = self.clip(rect) else {
            return;
        };
        if disposal == Disposal::Previous {
            self.save(clipped);
        } else {
            self.saved.clear();
        }
        // 0 stands for "leave alone": no opaque pixel is 0.
        let mut palette = [Px::TRANSPARENT; 256];
        for (slot, colour) in palette.iter_mut().zip(table) {
            *slot = Px::rgb(*colour);
        }
        if let Some(t) = t {
            palette[usize::from(t)] = Px::TRANSPARENT;
        }
        let stride = usize::from(rect.w);
        for (line, y) in clipped.rows().enumerate() {
            let source = &indices[line * stride..line * stride + usize::from(clipped.w)];
            let target = &mut self.canvas[y * self.width + clipped.left()..][..source.len()];
            for (pixel, &index) in target.iter_mut().zip(source) {
                let colour = palette[usize::from(index)];
                if colour != Px::TRANSPARENT {
                    *pixel = colour;
                }
            }
        }
    }

    /// Advance a planned frame to the canvas it leaves after disposal.
    pub(crate) fn apply_ending(&mut self, rect: Rect, target: &[Px], disposal: Disposal) {
        self.saved_rect = None;
        self.saved.clear();
        match disposal {
            Disposal::Previous => {}
            Disposal::Background => self.dispose(rect, disposal),
            Disposal::Keep => {
                let Some(rect) = self.clip(rect) else { return };
                for y in rect.rows() {
                    let row = y * self.width;
                    let span = row + rect.left()..row + rect.right();
                    self.canvas[span.clone()].copy_from_slice(&target[span]);
                }
            }
        }
    }

    pub(crate) fn dispose(&mut self, rect: Rect, disposal: Disposal) {
        match disposal {
            Disposal::Keep => {}
            Disposal::Background => {
                if let Some(rect) = self.clip(rect) {
                    for y in rect.rows() {
                        let row = y * self.width;
                        self.canvas[row + rect.left()..row + rect.right()].fill(Px::TRANSPARENT);
                    }
                }
            }
            Disposal::Previous => {
                if let Some(saved) = self.saved_rect {
                    let stride = usize::from(saved.w);
                    for (line, y) in saved.rows().enumerate() {
                        let row = y * self.width;
                        self.canvas[row + saved.left()..row + saved.right()]
                            .copy_from_slice(&self.saved[line * stride..(line + 1) * stride]);
                    }
                }
            }
        }
        self.saved_rect = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [u8; 3] = [255, 0, 0];
    const BLUE: [u8; 3] = [0, 0, 255];

    fn rect(x: u16, y: u16, w: u16, h: u16) -> Rect {
        Rect { x, y, w, h }
    }

    #[test]
    fn transparent_and_out_of_table_indices_leave_the_canvas() {
        let mut screen = Screen::new(2, 1);
        screen.draw(rect(0, 0, 2, 1), &[0, 0], &[RED], None, Disposal::Keep);
        // Index 1 is the transparent index, index 7 is past the table.
        screen.draw(
            rect(0, 0, 2, 1),
            &[1, 7],
            &[RED, BLUE],
            Some(1),
            Disposal::Keep,
        );
        assert_eq!(screen.canvas(), &[Px::rgb(RED), Px::rgb(RED)]);
        screen.draw(
            rect(0, 0, 2, 1),
            &[1, 1],
            &[RED, BLUE],
            None,
            Disposal::Keep,
        );
        assert_eq!(screen.canvas(), &[Px::rgb(BLUE), Px::rgb(BLUE)]);
    }

    #[test]
    fn disposals() {
        let mut screen = Screen::new(3, 1);
        screen.draw(rect(0, 0, 3, 1), &[0, 0, 0], &[RED], None, Disposal::Keep);
        assert!(screen.saved.is_empty());
        screen.dispose(rect(0, 0, 3, 1), Disposal::Keep);

        screen.draw(rect(1, 0, 2, 1), &[0, 0], &[BLUE], None, Disposal::Previous);
        assert_eq!(screen.canvas()[2], Px::rgb(BLUE));
        let mut previous = screen.clone();
        previous.dispose(rect(1, 0, 2, 1), Disposal::Previous);
        assert_eq!(previous.canvas(), &[Px::rgb(RED); 3]);
        screen.draw(
            rect(1, 0, 2, 1),
            &[0, 0],
            &[BLUE],
            None,
            Disposal::Background,
        );
        assert!(screen.saved.is_empty() && screen.saved_rect.is_none());
        screen.dispose(rect(1, 0, 2, 1), Disposal::Background);
        assert_eq!(
            screen.canvas(),
            &[Px::rgb(RED), Px::TRANSPARENT, Px::TRANSPARENT]
        );
    }

    #[test]
    fn rectangles_are_clipped_to_the_canvas() {
        let mut screen = Screen::new(2, 2);
        screen.draw(rect(1, 1, 3, 3), &[0; 9], &[RED], None, Disposal::Keep);
        assert_eq!(screen.canvas()[3], Px::rgb(RED));
        assert_eq!(screen.canvas()[..3], [Px::TRANSPARENT; 3]);
        screen.draw(rect(5, 5, 1, 1), &[0], &[BLUE], None, Disposal::Background);
        screen.dispose(rect(5, 5, 1, 1), Disposal::Background);
        assert_eq!(screen.canvas()[3], Px::rgb(RED));
    }

    #[test]
    fn previous_of_the_first_frame_is_the_blank_canvas() {
        let mut screen = Screen::new(1, 1);
        screen.draw(rect(0, 0, 1, 1), &[0], &[RED], None, Disposal::Previous);
        screen.dispose(rect(0, 0, 1, 1), Disposal::Previous);
        assert_eq!(screen.canvas(), &[Px::TRANSPARENT]);
    }
}
