use crate::{encode::EncodedBlock, DecodeError};

mod cdef;
mod deblock;

pub(super) struct Cdef {
    pub(super) damping: u8,
    pub(super) luma: [u8; 2],
    pub(super) chroma: [u8; 2],
}

pub(super) struct Filters {
    pub(super) levels: [u8; 4],
    pub(super) sharpness: u8,
    pub(super) cdef: Option<Cdef>,
}

impl Filters {
    pub(super) fn apply(
        &self,
        pixels: &mut [[u16; 3]],
        visible: [usize; 2],
        padded: [usize; 2],
        depth: u8,
        blocks: &[EncodedBlock],
    ) -> Result<(), DecodeError> {
        deblock::apply(
            pixels,
            visible,
            padded,
            depth,
            blocks,
            self.levels,
            self.sharpness,
        );
        if let Some(cdef) = &self.cdef {
            cdef.apply(pixels, padded, depth, blocks)?;
        }
        Ok(())
    }
}
