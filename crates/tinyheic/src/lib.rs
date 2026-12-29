//! Pure-Rust HEIC still image encoder with auxiliary alpha, Display P3, multi-tile grids,
//! and ISO/IEC 23008-12 EXIF/XMP metadata support.

pub use tinymedia_hevc::{
    encode_still_rgba_heic, encode_still_rgba_heic_with_alpha_qp,
    encode_still_rgba_heic_with_metadata, write_still, Color, Still, StillMetadata, WriteError,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_heic_still_with_metadata_and_alpha() {
        let mut rgba = vec![0u8; 64 * 64 * 4];
        for y in 0..64 {
            for x in 0..64 {
                let i = (y * 64 + x) * 4;
                rgba[i] = (x * 4) as u8;
                rgba[i + 1] = (y * 4) as u8;
                rgba[i + 2] = 128;
                rgba[i + 3] = if x < 32 { 255 } else { 180 };
            }
        }
        let meta = StillMetadata {
            exif: Some(b"MM\0*\0\0\0\0\0"),
            xmp: Some(b"<x:xmpmeta/>"),
        };
        let heic = encode_still_rgba_heic_with_metadata(&rgba, 64, 64, 28, None, None, meta).unwrap();
        assert_eq!(&heic[4..12], b"ftypheic");
        assert!(heic.windows(4).any(|b| b == b"auxl"));
        assert!(heic.windows(4).any(|b| b == b"Exif"));
    }
}
