//! What `decode` keeps of the source file's own frames: rectangle, index plane, colour table,
//! transparent index and disposal, at most one byte per rectangle pixel. Exact mode replays a
//! frame from here when the frame it planned itself needs more than 256 colours.
//!
//! None of this is trusted for meaning. What a viewer sees is always computed through `Screen`;
//! the structure is only copied back into a new LZW stream, and the copy is checked by drawing
//! it.

/// A rectangle of the canvas, always inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rect {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
}

impl Rect {
    pub(crate) fn full(width: u16, height: u16) -> Rect {
        Rect {
            x: 0,
            y: 0,
            w: width,
            h: height,
        }
    }

    pub(crate) fn area(self) -> usize {
        usize::from(self.w) * usize::from(self.h)
    }

    pub(crate) fn left(self) -> usize {
        usize::from(self.x)
    }

    pub(crate) fn top(self) -> usize {
        usize::from(self.y)
    }

    pub(crate) fn right(self) -> usize {
        usize::from(self.x) + usize::from(self.w)
    }

    pub(crate) fn bottom(self) -> usize {
        usize::from(self.y) + usize::from(self.h)
    }

    pub(crate) fn rows(self) -> std::ops::Range<usize> {
        self.top()..self.bottom()
    }

    pub(crate) fn union(self, other: Rect) -> Rect {
        let left = self.left().min(other.left());
        let top = self.top().min(other.top());
        let right = self.right().max(other.right());
        let bottom = self.bottom().max(other.bottom());
        Rect {
            x: left as u16,
            y: top as u16,
            w: (right - left) as u16,
            h: (bottom - top) as u16,
        }
    }

    /// The part of the rectangle inside a canvas; None when nothing is left.
    pub(crate) fn clipped(self, width: u16, height: u16) -> Option<Rect> {
        let right = self.right().min(usize::from(width));
        let bottom = self.bottom().min(usize::from(height));
        (self.left() < right && self.top() < bottom).then(|| Rect {
            x: self.x,
            y: self.y,
            w: (right - self.left()) as u16,
            h: (bottom - self.top()) as u16,
        })
    }
}

/// What happens to a frame's rectangle once its delay is over. A source's "unspecified" (0) is
/// `Keep`, the way browsers read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Disposal {
    Keep,
    Background,
    Previous,
}

impl Disposal {
    pub(crate) fn code(self) -> u8 {
        match self {
            Disposal::Keep => 1,
            Disposal::Background => 2,
            Disposal::Previous => 3,
        }
    }
}

pub(crate) type Table = Box<[[u8; 3]]>;

/// The frames of the source, and its global colour table.
pub(crate) struct SourceStructure {
    pub global: Option<Table>,
    pub frames: Vec<SourceFrame>,
    /// Original compressed packets, retained so a good source LZW parse need not be lost.
    pub original: Option<Box<[u8]>>,
}

/// One source frame, made canonical by `decode`: its rectangle is inside the canvas, its index
/// plane is in row order, every index is a slot of the table, and a transparent index is a slot
/// too. Pixels the file drew with an index past its table (a viewer leaves the canvas alone
/// there) are the transparent index.
pub(crate) struct SourceFrame {
    pub rect: Rect,
    pub indices: Box<[u8]>,
    /// None: the global table.
    pub table: Option<Table>,
    pub transparent: Option<u8>,
    pub disposal: Disposal,
}

impl SourceStructure {
    pub(crate) fn table_of<'a>(&'a self, frame: &'a SourceFrame) -> &'a [[u8; 3]] {
        match (&frame.table, &self.global) {
            (Some(local), _) => local,
            (None, Some(global)) => global,
            (None, None) => &[],
        }
    }
}
