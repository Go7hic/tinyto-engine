//! Complete Classic TIFF/EP & Adobe DNG (1.0–1.7) container parser, lossless recompressor,
//! and serializer supporting IFD chains, SubIFDs, ExifIFD, GPSIFD, InteropIFD, and Apple ProRAW.

use std::collections::HashSet;

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use tinypng::{deflate, inflate};

use crate::{ljpeg, packed, DngCodec, DngCompressionMode, DngInfo, DngOptions, DngOutput, Error};

// Standard TIFF / TIFF-EP / DNG tag IDs
pub const TAG_NEW_SUBFILE_TYPE: u16 = 254;
pub const TAG_WIDTH: u16 = 256;
pub const TAG_HEIGHT: u16 = 257;
pub const TAG_BITS_PER_SAMPLE: u16 = 258;
pub const TAG_COMPRESSION: u16 = 259;
pub const TAG_PHOTOMETRIC: u16 = 262;
pub const TAG_MAKE: u16 = 271;
pub const TAG_MODEL: u16 = 272;
pub const TAG_STRIP_OFFSETS: u16 = 273;
pub const TAG_SAMPLES_PER_PIXEL: u16 = 277;
pub const TAG_ROWS_PER_STRIP: u16 = 278;
pub const TAG_STRIP_BYTE_COUNTS: u16 = 279;
pub const TAG_PLANAR_CONFIG: u16 = 284;
pub const TAG_PREDICTOR: u16 = 317;
pub const TAG_TILE_WIDTH: u16 = 322;
pub const TAG_TILE_LENGTH: u16 = 323;
pub const TAG_TILE_OFFSETS: u16 = 324;
pub const TAG_TILE_BYTE_COUNTS: u16 = 325;
pub const TAG_SUB_IFDS: u16 = 330;
pub const TAG_SAMPLE_FORMAT: u16 = 339;
pub const TAG_JPEG_INTERCHANGE_FORMAT: u16 = 513;
pub const TAG_JPEG_INTERCHANGE_LENGTH: u16 = 514;
pub const TAG_CFA_REPEAT_PATTERN_DIM: u16 = 33421;
pub const TAG_EXIF_IFD: u16 = 34665;
pub const TAG_GPS_IFD: u16 = 34853;
pub const TAG_MAKER_NOTE: u16 = 37500;
pub const TAG_INTEROP_IFD: u16 = 40965;
pub const TAG_DNG_VERSION: u16 = 50706;
pub const TAG_DNG_BACKWARD_VERSION: u16 = 50707;
pub const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
pub const TAG_RAW_IMAGE_DIGEST: u16 = 50972;
pub const TAG_NEW_RAW_IMAGE_DIGEST: u16 = 51111;
pub const TAG_PROFILE_GAIN_TABLE_MAP: u16 = 52525;

// TIFF field types
pub const TYPE_BYTE: u16 = 1;
pub const TYPE_ASCII: u16 = 2;
pub const TYPE_SHORT: u16 = 3;
pub const TYPE_LONG: u16 = 4;
pub const TYPE_RATIONAL: u16 = 5;
pub const TYPE_SBYTE: u16 = 6;
pub const TYPE_UNDEFINED: u16 = 7;
pub const TYPE_SSHORT: u16 = 8;
pub const TYPE_SLONG: u16 = 9;
pub const TYPE_SRATIONAL: u16 = 10;
pub const TYPE_FLOAT: u16 = 11;
pub const TYPE_DOUBLE: u16 = 12;
pub const TYPE_IFD: u16 = 13;

// TIFF / DNG compression values
pub const COMP_NONE: u32 = 1;
pub const COMP_JPEG: u32 = 7;
pub const COMP_DEFLATE: u32 = 8;
pub const COMP_LEGACY_DEFLATE: u32 = 32946;
pub const COMP_LOSSY_JPEG: u32 = 34892;
pub const COMP_JXL: u32 = 52546;

// Photometric interpretations
pub const PHOTO_BLACK_IS_ZERO: u32 = 1;
pub const PHOTO_RGB: u32 = 2;
pub const PHOTO_CFA: u32 = 32803;
pub const PHOTO_LINEAR_RAW: u32 = 34892;

// Safety bounds
const MAX_DNG_BYTES: usize = 512 * 1024 * 1024;
const MAX_IFD_DEPTH: usize = 8;
const MAX_IFDS_TOTAL: usize = 64;
const MAX_BLOCKS_PER_IFD: usize = 65_536;
const MAX_DECODED_PIXELS: usize = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Endian {
    pub little: bool,
}

impl Endian {
    pub fn u16(self, b: &[u8]) -> u16 {
        let a = [b[0], b[1]];
        if self.little { u16::from_le_bytes(a) } else { u16::from_be_bytes(a) }
    }

    pub fn u32(self, b: &[u8]) -> u32 {
        let a = [b[0], b[1], b[2], b[3]];
        if self.little { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }
    }

    pub fn short(self, v: u16) -> [u8; 2] {
        if self.little { v.to_le_bytes() } else { v.to_be_bytes() }
    }

    pub fn long(self, v: u32) -> [u8; 4] {
        if self.little { v.to_le_bytes() } else { v.to_be_bytes() }
    }
}

pub fn type_size(kind: u16) -> Option<usize> {
    match kind {
        TYPE_BYTE | TYPE_ASCII | TYPE_SBYTE | TYPE_UNDEFINED => Some(1),
        TYPE_SHORT | TYPE_SSHORT => Some(2),
        TYPE_LONG | TYPE_SLONG | TYPE_FLOAT | TYPE_IFD => Some(4),
        TYPE_RATIONAL | TYPE_SRATIONAL | TYPE_DOUBLE => Some(8),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagValue {
    pub id: u16,
    pub kind: u16,
    pub count: u32,
    pub data: Vec<u8>,
}

impl TagValue {
    pub fn ints(&self, endian: Endian) -> Option<Vec<u32>> {
        let count = self.count as usize;
        match self.kind {
            TYPE_BYTE => Some(self.data.iter().take(count).map(|&v| u32::from(v)).collect()),
            TYPE_SHORT => Some(
                self.data
                    .chunks_exact(2)
                    .take(count)
                    .map(|c| u32::from(endian.u16(c)))
                    .collect(),
            ),
            TYPE_LONG | TYPE_IFD => Some(
                self.data
                    .chunks_exact(4)
                    .take(count)
                    .map(|c| endian.u32(c))
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn first_int(&self, endian: Endian) -> Option<u32> {
        self.ints(endian)?.into_iter().next()
    }

    pub fn as_ascii(&self) -> Option<String> {
        if self.kind != TYPE_ASCII {
            return None;
        }
        let trimmed = self
            .data
            .iter()
            .copied()
            .take_while(|&b| b != 0)
            .collect::<Vec<_>>();
        String::from_utf8(trimmed).ok()
    }
}

#[derive(Clone, Debug)]
pub struct RawIfd {
    pub tags: Vec<TagValue>,
    pub sub_ifds: Vec<RawIfd>,
    pub exif_ifd: Option<Box<RawIfd>>,
    pub gps_ifd: Option<Box<RawIfd>>,
    pub interop_ifd: Option<Box<RawIfd>>,
    /// Raw strip or tile payloads (`None` if this IFD is metadata-only like Exif/GPS).
    pub blocks: Vec<Vec<u8>>,
    /// Embedded JPEG thumbnail blob (tags 513/514) if present in this IFD.
    pub jpeg_interchange: Option<Vec<u8>>,
    /// Whether blocks came from `TileOffsets` (true) or `StripOffsets` (false).
    pub tiled: bool,
    /// Original byte offset of `MakerNote` tag data if present in this IFD.
    pub maker_note_offset: Option<usize>,
}

impl RawIfd {
    pub fn tag(&self, id: u16) -> Option<&TagValue> {
        self.tags.iter().find(|t| t.id == id)
    }

    pub fn int(&self, id: u16, endian: Endian, default: u32) -> u32 {
        self.tag(id).and_then(|t| t.first_int(endian)).unwrap_or(default)
    }

    pub fn set_tag(&mut self, tag: TagValue) {
        if let Some(existing) = self.tags.iter_mut().find(|t| t.id == tag.id) {
            *existing = tag;
        } else {
            self.tags.push(tag);
            self.tags.sort_by_key(|t| t.id);
        }
    }

    pub fn remove_tag(&mut self, id: u16) {
        self.tags.retain(|t| t.id != id);
    }
}

#[derive(Clone, Debug)]
pub struct DngFile {
    pub endian: Endian,
    pub ifds: Vec<RawIfd>,
}

const MAX_PINNED_MAKERNOTE_OFFSET: usize = 2 * 1024 * 1024;

/// Returns `true` if a `MakerNote` payload uses a known self-relative header so relocating it
/// to a new file offset preserves all internal pointers.
fn is_safe_relocatable_makernote(data: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[
        b"Apple iOS\0",
        b"Nikon\0\x02",
        b"FUJIFILM",
        b"OLYMPUS\0II",
        b"OLYMPUS\0MM",
        b"SIGMA\0",
        b"FOVEON\0",
        b"Hasselblad",
        b"Adobe",
        b"KDK",
    ];
    PREFIXES.iter().any(|p| data.starts_with(p))
}

/// Verify that an IFD-structured `MakerNote` whose payload sits at `file_offset` only references
/// value offsets inside its own byte range (`[file_offset .. file_offset + data.len()]` or
/// self-relative `[0 .. data.len()]`). Opaque MakerNotes or ones whose pointers escape their own
/// tag range return `false` so we refuse to rewrite rather than risk dangling pointers.
fn makernote_offsets_contained(data: &[u8], file_offset: usize, file_endian: Endian) -> bool {
    let (ifd_start, endian) = if data.starts_with(b"Ricoh\0\0\0") {
        (8usize, Endian { little: false })
    } else if data.starts_with(b"PENTAX \0MM") {
        (10, Endian { little: false })
    } else if data.starts_with(b"PENTAX \0II") {
        (10, Endian { little: true })
    } else if data.starts_with(b"AOC\0MM") {
        (6, Endian { little: false })
    } else if data.starts_with(b"AOC\0II") {
        (6, Endian { little: true })
    } else if data.starts_with(b"Panasonic\0\0\0")
        || data.starts_with(b"SONY DSC \0\0\0")
        || data.starts_with(b"SONY CAM \0\0\0")
    {
        (12, file_endian)
    } else if data.starts_with(b"LEICA\0\0\0") {
        (8, file_endian)
    } else {
        (0, file_endian)
    };

    if ifd_start + 2 > data.len() {
        return false;
    }
    let count = usize::from(endian.u16(&data[ifd_start..ifd_start + 2]));
    if count == 0 || count > 512 {
        return false;
    }
    let Some(table_end) = count
        .checked_mul(12)
        .and_then(|n| (ifd_start + 2).checked_add(n))
    else {
        return false;
    };
    if table_end > data.len() {
        return false;
    }
    let Some(mn_end) = file_offset.checked_add(data.len()) else {
        return false;
    };
    for i in 0..count {
        let e = &data[ifd_start + 2 + i * 12..ifd_start + 2 + (i + 1) * 12];
        let kind = endian.u16(&e[2..4]);
        let Some(esize) = type_size(kind) else {
            return false;
        };
        let cnt = endian.u32(&e[4..8]) as usize;
        let Some(byte_len) = cnt.checked_mul(esize) else {
            return false;
        };
        if byte_len > 4 {
            let val_off = endian.u32(&e[8..12]) as usize;
            let Some(val_end) = val_off.checked_add(byte_len) else {
                return false;
            };
            let inside_abs = val_off >= file_offset && val_end <= mn_end;
            let inside_rel = val_end <= data.len();
            if !inside_abs && !inside_rel {
                return false;
            }
        }
    }
    true
}

fn collect_pinned_makernotes_in_ifd<'a>(
    ifd: &'a RawIfd,
    file_endian: Endian,
    out: &mut Vec<(usize, &'a [u8])>,
) -> Result<(), Error> {
    if let Some(tag) = ifd.tag(TAG_MAKER_NOTE) {
        if tag.data.len() > 4 && !is_safe_relocatable_makernote(&tag.data) {
            let off = ifd.maker_note_offset.ok_or(Error::Unsupported(
                "MakerNote may contain absolute TIFF offsets that cannot safely be relocated",
            ))?;
            if off < 8
                || off > MAX_PINNED_MAKERNOTE_OFFSET
                || !makernote_offsets_contained(&tag.data, off, file_endian)
            {
                return Err(Error::Unsupported(
                    "MakerNote contains opaque or out-of-range offsets that cannot safely be preserved",
                ));
            }
            let end = off
                .checked_add(tag.data.len())
                .ok_or(Error::Invalid("MakerNote range overflow"))?;
            let _ = checked_u32_offset(end)?;
            out.push((off, tag.data.as_slice()));
        }
    }
    if let Some(exif) = &ifd.exif_ifd {
        collect_pinned_makernotes_in_ifd(exif, file_endian, out)?;
    }
    if let Some(gps) = &ifd.gps_ifd {
        collect_pinned_makernotes_in_ifd(gps, file_endian, out)?;
    }
    if let Some(interop) = &ifd.interop_ifd {
        collect_pinned_makernotes_in_ifd(interop, file_endian, out)?;
    }
    for sub in &ifd.sub_ifds {
        collect_pinned_makernotes_in_ifd(sub, file_endian, out)?;
    }
    Ok(())
}

/// Collects non-self-relative `MakerNote` payloads whose internal offsets are verified to lie
/// completely within their own tag range, so pinning them at their exact original file offsets
/// preserves every vendor pointer.
fn collect_pinned_makernotes<'a>(
    ifds: &'a [RawIfd],
    file_endian: Endian,
) -> Result<Vec<(usize, &'a [u8])>, Error> {
    let mut pinned = Vec::new();
    for ifd in ifds {
        collect_pinned_makernotes_in_ifd(ifd, file_endian, &mut pinned)?;
    }
    pinned.sort_by_key(|(off, _)| *off);

    let mut deduped: Vec<(usize, &'a [u8])> = Vec::with_capacity(pinned.len());
    for (off, data) in pinned {
        if let Some((prev_off, prev_data)) = deduped.last() {
            if *prev_off == off && *prev_data == data {
                continue;
            }
            if prev_off.saturating_add(prev_data.len()) > off {
                return Err(Error::Unsupported(
                    "overlapping MakerNote ranges cannot safely be preserved",
                ));
            }
        }
        deduped.push((off, data));
    }
    Ok(deduped)
}

fn span(source: &[u8], offset: usize, len: usize) -> Result<&[u8], Error> {
    let end = offset
        .checked_add(len)
        .ok_or(Error::Invalid("offset overflow"))?;
    source
        .get(offset..end)
        .ok_or(Error::Invalid("out-of-bounds TIFF offset"))
}

fn parse_ifd(
    source: &[u8],
    offset: usize,
    endian: Endian,
    depth: usize,
    visited: &mut HashSet<usize>,
    total_ifds: &mut usize,
) -> Result<(RawIfd, usize), Error> {
    if depth > MAX_IFD_DEPTH {
        return Err(Error::Unsupported("IFD nesting too deep"));
    }
    if !visited.insert(offset) {
        return Err(Error::Invalid("cyclic IFD pointer"));
    }
    *total_ifds += 1;
    if *total_ifds > MAX_IFDS_TOTAL {
        return Err(Error::Unsupported("too many IFDs"));
    }

    let count_bytes = span(source, offset, 2)?;
    let entry_count = usize::from(endian.u16(count_bytes));
    let entries_start = offset + 2;
    let entries_bytes = entry_count
        .checked_mul(12)
        .ok_or(Error::Invalid("IFD entry count overflow"))?;
    let next_ptr_offset = entries_start
        .checked_add(entries_bytes)
        .ok_or(Error::Invalid("IFD table overflow"))?;
    let next_ifd = endian.u32(span(source, next_ptr_offset, 4)?) as usize;

    let mut tags = Vec::with_capacity(entry_count);
    let mut sub_ifd_offsets = Vec::new();
    let mut exif_offset = None;
    let mut gps_offset = None;
    let mut interop_offset = None;
    let mut maker_note_offset = None;

    for i in 0..entry_count {
        let e = span(source, entries_start + i * 12, 12)?;
        let id = endian.u16(&e[0..2]);
        let kind = endian.u16(&e[2..4]);
        let count = endian.u32(&e[4..8]);
        let elem_size = type_size(kind).ok_or(Error::Unsupported("unknown TIFF field type"))?;
        let byte_len = (count as usize)
            .checked_mul(elem_size)
            .ok_or(Error::Invalid("tag payload overflow"))?;
        let (data, data_offset) = if byte_len <= 4 {
            (&e[8..8 + byte_len], entries_start + i * 12 + 8)
        } else {
            let val_off = endian.u32(&e[8..12]) as usize;
            (span(source, val_off, byte_len)?, val_off)
        };

        let tag = TagValue {
            id,
            kind,
            count,
            data: data.to_vec(),
        };

        match id {
            TAG_SUB_IFDS => {
                if let Some(offs) = tag.ints(endian) {
                    sub_ifd_offsets.extend(offs.into_iter().map(|o| o as usize));
                }
            }
            TAG_EXIF_IFD => {
                exif_offset = tag.first_int(endian).map(|o| o as usize);
            }
            TAG_GPS_IFD => {
                gps_offset = tag.first_int(endian).map(|o| o as usize);
            }
            TAG_INTEROP_IFD => {
                interop_offset = tag.first_int(endian).map(|o| o as usize);
            }
            TAG_MAKER_NOTE => {
                maker_note_offset = Some(data_offset);
                tags.push(tag);
            }
            _ => tags.push(tag),
        }
    }

    // Parse image strip or tile blocks if present.
    let mut blocks = Vec::new();
    let mut tiled = false;
    let tile_offs = tags.iter().find(|t| t.id == TAG_TILE_OFFSETS);
    let tile_cnts = tags.iter().find(|t| t.id == TAG_TILE_BYTE_COUNTS);
    let strip_offs = tags.iter().find(|t| t.id == TAG_STRIP_OFFSETS);
    let strip_cnts = tags.iter().find(|t| t.id == TAG_STRIP_BYTE_COUNTS);

    if let (Some(offs), Some(cnts)) = (tile_offs, tile_cnts) {
        tiled = true;
        let o = offs.ints(endian).ok_or(Error::Invalid("bad TileOffsets"))?;
        let c = cnts.ints(endian).ok_or(Error::Invalid("bad TileByteCounts"))?;
        if o.len() != c.len() || o.len() > MAX_BLOCKS_PER_IFD {
            return Err(Error::Invalid("mismatched or excessive tile tables"));
        }
        for (off, len) in o.into_iter().zip(c) {
            blocks.push(span(source, off as usize, len as usize)?.to_vec());
        }
    } else if let (Some(offs), Some(cnts)) = (strip_offs, strip_cnts) {
        tiled = false;
        let o = offs.ints(endian).ok_or(Error::Invalid("bad StripOffsets"))?;
        let c = cnts.ints(endian).ok_or(Error::Invalid("bad StripByteCounts"))?;
        if o.len() != c.len() || o.len() > MAX_BLOCKS_PER_IFD {
            return Err(Error::Invalid("mismatched or excessive strip tables"));
        }
        for (off, len) in o.into_iter().zip(c) {
            blocks.push(span(source, off as usize, len as usize)?.to_vec());
        }
    }

    // Parse JPEGInterchangeFormat (thumbnail blob) if present.
    let jpeg_interchange = match (
        tags.iter().find(|t| t.id == TAG_JPEG_INTERCHANGE_FORMAT),
        tags.iter().find(|t| t.id == TAG_JPEG_INTERCHANGE_LENGTH),
    ) {
        (Some(off_tag), Some(len_tag)) => {
            let off = off_tag.first_int(endian).ok_or(Error::Invalid("bad JPEGInterchangeFormat"))? as usize;
            let len = len_tag.first_int(endian).ok_or(Error::Invalid("bad JPEGInterchangeFormatLength"))? as usize;
            Some(span(source, off, len)?.to_vec())
        }
        _ => None,
    };

    // Strip pointer/layout table tags that will be regenerated during serialization.
    tags.retain(|t| {
        !matches!(
            t.id,
            TAG_STRIP_OFFSETS
                | TAG_STRIP_BYTE_COUNTS
                | TAG_TILE_OFFSETS
                | TAG_TILE_BYTE_COUNTS
                | TAG_JPEG_INTERCHANGE_FORMAT
                | TAG_JPEG_INTERCHANGE_LENGTH
        )
    });

    let mut sub_ifds = Vec::with_capacity(sub_ifd_offsets.len());
    for sub_off in sub_ifd_offsets {
        if sub_off != 0 {
            let (sub, _) = parse_ifd(source, sub_off, endian, depth + 1, visited, total_ifds)?;
            sub_ifds.push(sub);
        }
    }
    let exif_ifd = match exif_offset {
        Some(off) if off != 0 => {
            Some(Box::new(parse_ifd(source, off, endian, depth + 1, visited, total_ifds)?.0))
        }
        _ => None,
    };
    let gps_ifd = match gps_offset {
        Some(off) if off != 0 => {
            Some(Box::new(parse_ifd(source, off, endian, depth + 1, visited, total_ifds)?.0))
        }
        _ => None,
    };
    let interop_ifd = match interop_offset {
        Some(off) if off != 0 => {
            Some(Box::new(parse_ifd(source, off, endian, depth + 1, visited, total_ifds)?.0))
        }
        _ => None,
    };

    Ok((
        RawIfd {
            tags,
            sub_ifds,
            exif_ifd,
            gps_ifd,
            interop_ifd,
            blocks,
            jpeg_interchange,
            tiled,
            maker_note_offset,
        },
        next_ifd,
    ))
}

impl DngFile {
    pub fn parse(source: &[u8]) -> Result<Self, Error> {
        if source.len() > MAX_DNG_BYTES {
            return Err(Error::Unsupported("DNG exceeds 512 MiB limit"));
        }
        let header = source.get(..8).ok_or(Error::Invalid("short TIFF/DNG header"))?;
        let little = match &header[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err(Error::Invalid("invalid TIFF byte order mark")),
        };
        let endian = Endian { little };
        match endian.u16(&header[2..4]) {
            42 => {}
            43 => return Err(Error::Unsupported("BigTIFF is not supported")),
            _ => return Err(Error::Invalid("invalid TIFF magic number")),
        }

        let mut offset = endian.u32(&header[4..8]) as usize;
        let mut visited = HashSet::new();
        let mut total_ifds = 0usize;
        let mut ifds = Vec::new();
        while offset != 0 {
            let (ifd, next) = parse_ifd(source, offset, endian, 0, &mut visited, &mut total_ifds)?;
            ifds.push(ifd);
            offset = next;
        }
        if ifds.is_empty() {
            return Err(Error::Invalid("TIFF/DNG contains no IFDs"));
        }
        Ok(Self { endian, ifds })
    }

    /// True if IFD0 carries `DNGVersion` (tag 50706).
    pub fn is_dng(&self) -> bool {
        self.ifds
            .first()
            .and_then(|ifd| ifd.tag(TAG_DNG_VERSION))
            .is_some()
    }

    pub fn dng_version(&self) -> Option<[u8; 4]> {
        let data = &self.ifds.first()?.tag(TAG_DNG_VERSION)?.data;
        if data.len() >= 4 {
            Some([data[0], data[1], data[2], data[3]])
        } else {
            None
        }
    }

    /// Serialize the complete DNG file back to classic 32-bit TIFF bytes with sorted tags and
    /// word-aligned payloads. Any non-self-relative `MakerNote` is pinned at its exact original
    /// file offset so internal absolute TIFF pointers remain intact.
    pub fn serialize(&self) -> Result<Vec<u8>, Error> {
        let pinned = collect_pinned_makernotes(&self.ifds, self.endian)?;
        let mut out = Vec::with_capacity(64 * 1024);
        if self.endian.little {
            out.extend_from_slice(b"II");
        } else {
            out.extend_from_slice(b"MM");
        }
        out.extend_from_slice(&self.endian.short(42));
        out.extend_from_slice(&[0u8; 4]); // placeholder for IFD0 offset

        if let Some((last_off, last_data)) = pinned.last() {
            let max_end = last_off + last_data.len();
            out.resize(max_end, 0);
            for (off, data) in &pinned {
                out[*off..*off + data.len()].copy_from_slice(data);
            }
        }

        let mut prev_next_ptr = 4usize;
        for ifd in &self.ifds {
            let (ifd_off, next_ptr_off) = write_ifd_recursive(&mut out, ifd, self.endian)?;
            out[prev_next_ptr..prev_next_ptr + 4].copy_from_slice(&self.endian.long(ifd_off));
            prev_next_ptr = next_ptr_off;
        }
        Ok(out)
    }
}

fn align_even(out: &mut Vec<u8>) {
    if out.len() % 2 != 0 {
        out.push(0);
    }
}

fn checked_u32_offset(len: usize) -> Result<u32, Error> {
    u32::try_from(len).map_err(|_| Error::Unsupported("output exceeds 4 GiB classic TIFF limit"))
}

fn write_ifd_recursive(
    out: &mut Vec<u8>,
    ifd: &RawIfd,
    endian: Endian,
) -> Result<(u32, usize), Error> {
    // 1. Recursively serialize child IFDs first so their final offsets are known.
    let mut sub_offsets = Vec::with_capacity(ifd.sub_ifds.len());
    for sub in &ifd.sub_ifds {
        let (off, _) = write_ifd_recursive(out, sub, endian)?;
        sub_offsets.push(off);
    }
    let exif_off = match &ifd.exif_ifd {
        Some(child) => Some(write_ifd_recursive(out, child, endian)?.0),
        None => None,
    };
    let gps_off = match &ifd.gps_ifd {
        Some(child) => Some(write_ifd_recursive(out, child, endian)?.0),
        None => None,
    };
    let interop_off = match &ifd.interop_ifd {
        Some(child) => Some(write_ifd_recursive(out, child, endian)?.0),
        None => None,
    };

    // 2. Write image blocks (tiles or strips) and record offsets & byte counts.
    let mut block_offsets = Vec::with_capacity(ifd.blocks.len() * 4);
    let mut block_counts = Vec::with_capacity(ifd.blocks.len() * 4);
    for block in &ifd.blocks {
        align_even(out);
        let off = checked_u32_offset(out.len())?;
        let len = checked_u32_offset(block.len())?;
        block_offsets.extend_from_slice(&endian.long(off));
        block_counts.extend_from_slice(&endian.long(len));
        out.extend_from_slice(block);
    }

    // 3. Write JPEGInterchangeFormat thumbnail if present.
    let jpeg_thumb = if let Some(blob) = &ifd.jpeg_interchange {
        align_even(out);
        let off = checked_u32_offset(out.len())?;
        let len = checked_u32_offset(blob.len())?;
        out.extend_from_slice(blob);
        Some((off, len))
    } else {
        None
    };

    // 4. Assemble full sorted tag list for this IFD.
    let mut all_tags: Vec<TagValue> = ifd.tags.clone();
    if !ifd.blocks.is_empty() {
        let (off_id, cnt_id) = if ifd.tiled {
            (TAG_TILE_OFFSETS, TAG_TILE_BYTE_COUNTS)
        } else {
            (TAG_STRIP_OFFSETS, TAG_STRIP_BYTE_COUNTS)
        };
        let count = ifd.blocks.len() as u32;
        all_tags.push(TagValue {
            id: off_id,
            kind: TYPE_LONG,
            count,
            data: block_offsets,
        });
        all_tags.push(TagValue {
            id: cnt_id,
            kind: TYPE_LONG,
            count,
            data: block_counts,
        });
    }
    if let Some((off, len)) = jpeg_thumb {
        all_tags.push(TagValue {
            id: TAG_JPEG_INTERCHANGE_FORMAT,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(off).to_vec(),
        });
        all_tags.push(TagValue {
            id: TAG_JPEG_INTERCHANGE_LENGTH,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(len).to_vec(),
        });
    }
    if !sub_offsets.is_empty() {
        let mut buf = Vec::with_capacity(sub_offsets.len() * 4);
        for off in &sub_offsets {
            buf.extend_from_slice(&endian.long(*off));
        }
        all_tags.push(TagValue {
            id: TAG_SUB_IFDS,
            kind: TYPE_LONG,
            count: sub_offsets.len() as u32,
            data: buf,
        });
    }
    if let Some(off) = exif_off {
        all_tags.push(TagValue {
            id: TAG_EXIF_IFD,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(off).to_vec(),
        });
    }
    if let Some(off) = gps_off {
        all_tags.push(TagValue {
            id: TAG_GPS_IFD,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(off).to_vec(),
        });
    }
    if let Some(off) = interop_off {
        all_tags.push(TagValue {
            id: TAG_INTEROP_IFD,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(off).to_vec(),
        });
    }

    all_tags.sort_by_key(|t| t.id);

    // 5. Write out-of-line tag payloads (> 4 bytes) before the directory entries.
    let mut payload_offsets = vec![0u32; all_tags.len()];
    for (idx, tag) in all_tags.iter().enumerate() {
        if tag.data.len() > 4 {
            if tag.id == TAG_MAKER_NOTE && !is_safe_relocatable_makernote(&tag.data) {
                let pinned_off = ifd.maker_note_offset.ok_or(Error::Unsupported(
                    "MakerNote may contain absolute TIFF offsets that cannot safely be relocated",
                ))?;
                payload_offsets[idx] = checked_u32_offset(pinned_off)?;
            } else {
                align_even(out);
                payload_offsets[idx] = checked_u32_offset(out.len())?;
                out.extend_from_slice(&tag.data);
            }
        }
    }

    // 6. Write IFD header, entries, and next-IFD pointer (0).
    align_even(out);
    let dir_offset = checked_u32_offset(out.len())?;
    let entry_count = u16::try_from(all_tags.len()).map_err(|_| Error::Unsupported("too many tags in IFD"))?;
    out.extend_from_slice(&endian.short(entry_count));
    for (idx, tag) in all_tags.iter().enumerate() {
        out.extend_from_slice(&endian.short(tag.id));
        out.extend_from_slice(&endian.short(tag.kind));
        out.extend_from_slice(&endian.long(tag.count));
        if tag.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..tag.data.len()].copy_from_slice(&tag.data);
            out.extend_from_slice(&inline);
        } else {
            out.extend_from_slice(&endian.long(payload_offsets[idx]));
        }
    }
    let next_ptr_offset = out.len();
    out.extend_from_slice(&[0u8; 4]);
    Ok((dir_offset, next_ptr_offset))
}

/// Geometry and pixel type description of an image IFD.
#[derive(Clone, Copy, Debug)]
struct ImageSpec {
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bits_per_sample: u16,
    sample_format: u32, // 1 = uint, 3 = float
    photometric: u32,
    compression: u32,
    predictor: u32,
    tiled: bool,
    tile_w: usize,
    tile_h: usize,
    rows_per_strip: usize,
    cfa_repeat_rows: usize,
    cfa_repeat_cols: usize,
}

impl ImageSpec {
    fn from_ifd(ifd: &RawIfd, endian: Endian) -> Option<Self> {
        if ifd.blocks.is_empty() {
            return None;
        }
        let width = ifd.int(TAG_WIDTH, endian, 0) as usize;
        let height = ifd.int(TAG_HEIGHT, endian, 0) as usize;
        if width == 0 || height == 0 {
            return None;
        }
        if width.checked_mul(height)? > MAX_DECODED_PIXELS {
            return None;
        }
        let samples_per_pixel = ifd.int(TAG_SAMPLES_PER_PIXEL, endian, 1) as usize;
        if !(1..=4).contains(&samples_per_pixel) {
            return None;
        }
        if ifd.int(TAG_PLANAR_CONFIG, endian, 1) != 1 {
            return None;
        }
        let bps_list = ifd.tag(TAG_BITS_PER_SAMPLE)?.ints(endian)?;
        if bps_list.is_empty() {
            return None;
        }
        let first_bps = bps_list[0];
        if !bps_list.iter().all(|&b| b == first_bps) {
            return None;
        }
        let bits_per_sample = u16::try_from(first_bps).ok()?;
        let sample_format = if let Some(sf_tag) = ifd.tag(TAG_SAMPLE_FORMAT) {
            let sf_list = sf_tag.ints(endian)?;
            let first = *sf_list.first()?;
            if !sf_list.iter().all(|&v| v == first) {
                return None;
            }
            first
        } else {
            1
        };
        let photometric = ifd.int(TAG_PHOTOMETRIC, endian, u32::MAX);
        if !matches!(
            photometric,
            PHOTO_BLACK_IS_ZERO | PHOTO_RGB | PHOTO_CFA | PHOTO_LINEAR_RAW
        ) {
            return None;
        }
        let compression = ifd.int(TAG_COMPRESSION, endian, COMP_NONE);
        let predictor = ifd.int(TAG_PREDICTOR, endian, 1);

        let (tile_w, tile_h, rows_per_strip) = if ifd.tiled {
            let tw = ifd.int(TAG_TILE_WIDTH, endian, 0) as usize;
            let th = ifd.int(TAG_TILE_LENGTH, endian, 0) as usize;
            if tw == 0 || th == 0 {
                return None;
            }
            let expected = width.div_ceil(tw) * height.div_ceil(th);
            if expected != ifd.blocks.len() {
                return None;
            }
            (tw, th, 0)
        } else {
            let rps = ifd.int(TAG_ROWS_PER_STRIP, endian, height as u32) as usize;
            let rps = rps.clamp(1, height);
            let expected = height.div_ceil(rps);
            if expected != ifd.blocks.len() {
                return None;
            }
            (width, rps, rps)
        };

        let (cfa_repeat_rows, cfa_repeat_cols) = if photometric == PHOTO_CFA {
            if let Some(dim) = ifd.tag(TAG_CFA_REPEAT_PATTERN_DIM).and_then(|t| t.ints(endian)) {
                if dim.len() >= 2 && dim[0] >= 1 && dim[1] >= 1 {
                    (dim[0] as usize, dim[1] as usize)
                } else {
                    (2, 2)
                }
            } else {
                (2, 2)
            }
        } else {
            (1, 1)
        };

        Some(Self {
            width,
            height,
            samples_per_pixel,
            bits_per_sample,
            sample_format,
            photometric,
            compression,
            predictor,
            tiled: ifd.tiled,
            tile_w,
            tile_h,
            rows_per_strip,
            cfa_repeat_rows,
            cfa_repeat_cols,
        })
    }

    fn is_integer_raw(&self) -> bool {
        self.sample_format == 1 && matches!(self.bits_per_sample, 8 | 10 | 12 | 14 | 16)
    }

    fn is_float_raw(&self) -> bool {
        self.sample_format == 3 && matches!(self.bits_per_sample, 16 | 24 | 32)
    }

    fn is_cfa(&self) -> bool {
        self.photometric == PHOTO_CFA
    }

    fn block_dims(&self, index: usize) -> (usize, usize) {
        if self.tiled {
            (self.tile_w, self.tile_h)
        } else {
            let y0 = index * self.rows_per_strip;
            let h = self.rows_per_strip.min(self.height.saturating_sub(y0));
            (self.width, h)
        }
    }
}

/// Decoded full image plane for verification and optional re-tiling.
#[derive(Clone, PartialEq, Eq)]
enum DecodedRaster {
    Int {
        width: usize,
        height: usize,
        spp: usize,
        samples: Vec<u16>,
    },
    Float {
        width: usize,
        height: usize,
        spp: usize,
        bps: u16,
        bytes: Vec<u8>,
    },
}

fn decode_int_block(
    block: &[u8],
    bw: usize,
    bh: usize,
    spec: ImageSpec,
    endian: Endian,
) -> Result<Vec<u16>, Error> {
    let expected_samples = bw * bh * spec.samples_per_pixel;
    match spec.compression {
        COMP_NONE => packed::unpack_integer_samples(
            block,
            bw,
            bh,
            spec.samples_per_pixel,
            spec.bits_per_sample,
            endian.little,
        ),
        COMP_JPEG => {
            if !ljpeg::is_lossless_jpeg(block) {
                return Err(Error::Unsupported("lossy JPEG block in DNG IFD"));
            }
            let decoded = ljpeg::decode_bounded(block, expected_samples)?;
            if decoded.samples.len() != expected_samples {
                return Err(Error::Invalid("SOF3 decoded sample count mismatch"));
            }
            Ok(decoded.samples)
        }
        COMP_DEFLATE | COMP_LEGACY_DEFLATE => {
            let expected_bytes =
                packed::decoded_block_bytes(bw, bh, spec.samples_per_pixel, spec.bits_per_sample)?;
            let mut raw = inflate::decompress(block, expected_bytes)
                .map_err(|_| Error::Invalid("invalid DEFLATE block in DNG"))?;
            if raw.len() != expected_bytes {
                return Err(Error::Invalid("DEFLATE decoded length mismatch"));
            }
            match spec.predictor {
                1 => {}
                2 => packed::unpredict_horizontal_int(
                    &mut raw,
                    bw,
                    bh,
                    spec.samples_per_pixel,
                    spec.bits_per_sample,
                    endian.little,
                )?,
                _ => return Err(Error::Unsupported("unsupported integer TIFF predictor")),
            }
            packed::unpack_integer_samples(
                &raw,
                bw,
                bh,
                spec.samples_per_pixel,
                spec.bits_per_sample,
                endian.little,
            )
        }
        #[cfg(feature = "jxl")]
        COMP_JXL => {
            let decoded = crate::jxl_dng::decode_tile(
                block,
                bw,
                bh,
                spec.samples_per_pixel,
                spec.bits_per_sample,
            )?;
            if decoded.len() != expected_samples {
                return Err(Error::Invalid("JXL decoded sample count mismatch"));
            }
            Ok(decoded)
        }
        _ => Err(Error::Unsupported("unsupported DNG block compression")),
    }
}

fn decode_float_block(
    block: &[u8],
    bw: usize,
    bh: usize,
    spec: ImageSpec,
    endian: Endian,
) -> Result<Vec<u8>, Error> {
    let expected_bytes =
        packed::decoded_block_bytes(bw, bh, spec.samples_per_pixel, spec.bits_per_sample)?;
    match spec.compression {
        COMP_NONE => {
            if block.len() != expected_bytes {
                return Err(Error::Invalid("uncompressed float block length mismatch"));
            }
            Ok(block.to_vec())
        }
        COMP_DEFLATE | COMP_LEGACY_DEFLATE => {
            let raw = inflate::decompress(block, expected_bytes)
                .map_err(|_| Error::Invalid("invalid DEFLATE float block"))?;
            if raw.len() != expected_bytes {
                return Err(Error::Invalid("DEFLATE float block length mismatch"));
            }
            match spec.predictor {
                1 => Ok(raw),
                3 => packed::unpredict_floating_point(
                    &raw,
                    bw,
                    bh,
                    spec.samples_per_pixel,
                    spec.bits_per_sample,
                    endian.little,
                    1,
                ),
                34894 => packed::unpredict_floating_point(
                    &raw,
                    bw,
                    bh,
                    spec.samples_per_pixel,
                    spec.bits_per_sample,
                    endian.little,
                    2,
                ),
                34895 => packed::unpredict_floating_point(
                    &raw,
                    bw,
                    bh,
                    spec.samples_per_pixel,
                    spec.bits_per_sample,
                    endian.little,
                    4,
                ),
                _ => Err(Error::Unsupported("unsupported float TIFF predictor")),
            }
        }
        _ => Err(Error::Unsupported("unsupported float DNG compression")),
    }
}

/// Stream-verify a recompressed IFD against its original decoded raster tile-by-tile (or
/// strip-by-strip) in parallel without allocating a second full-image sample buffer.
fn verify_ifd_matches_raster(
    ifd: &RawIfd,
    spec: ImageSpec,
    endian: Endian,
    expected: &DecodedRaster,
) -> Result<bool, Error> {
    match expected {
        DecodedRaster::Int {
            width,
            height,
            spp,
            samples,
        } => {
            if !spec.is_integer_raw()
                || spec.width != *width
                || spec.height != *height
                || spec.samples_per_pixel != *spp
            {
                return Ok(false);
            }
            let tiles_x = if spec.tiled {
                spec.width.div_ceil(spec.tile_w)
            } else {
                1
            };
            let check_block = |(idx, block): (usize, &Vec<u8>)| -> Result<bool, Error> {
                let (bw, bh) = spec.block_dims(idx);
                let decoded = decode_int_block(block, bw, bh, spec, endian)?;
                if spec.tiled {
                    let tx = (idx % tiles_x) * spec.tile_w;
                    let ty = (idx / tiles_x) * spec.tile_h;
                    let copy_w = spec.tile_w.min(spec.width.saturating_sub(tx));
                    let copy_h = spec.tile_h.min(spec.height.saturating_sub(ty));
                    for row in 0..copy_h {
                        let exp_off = ((ty + row) * spec.width + tx) * *spp;
                        let dec_off = row * spec.tile_w * *spp;
                        if decoded[dec_off..dec_off + copy_w * *spp]
                            != samples[exp_off..exp_off + copy_w * *spp]
                        {
                            return Ok(false);
                        }
                    }
                } else {
                    let y0 = idx * spec.rows_per_strip;
                    let exp_off = y0 * spec.width * *spp;
                    let copy_len = bh * spec.width * *spp;
                    if decoded[..copy_len] != samples[exp_off..exp_off + copy_len] {
                        return Ok(false);
                    }
                }
                Ok(true)
            };
            #[cfg(not(target_arch = "wasm32"))]
            let results: Vec<bool> = ifd
                .blocks
                .par_iter()
                .enumerate()
                .map(check_block)
                .collect::<Result<Vec<_>, Error>>()?;
            #[cfg(target_arch = "wasm32")]
            let results: Vec<bool> = ifd
                .blocks
                .iter()
                .enumerate()
                .map(check_block)
                .collect::<Result<Vec<_>, Error>>()?;
            Ok(results.into_iter().all(|ok| ok))
        }
        DecodedRaster::Float {
            width,
            height,
            spp,
            bps,
            bytes,
        } => {
            if !spec.is_float_raw()
                || spec.width != *width
                || spec.height != *height
                || spec.samples_per_pixel != *spp
                || spec.bits_per_sample != *bps
            {
                return Ok(false);
            }
            let pixel_bytes = *spp * usize::from(*bps / 8);
            let tiles_x = if spec.tiled {
                spec.width.div_ceil(spec.tile_w)
            } else {
                1
            };
            let check_block = |(idx, block): (usize, &Vec<u8>)| -> Result<bool, Error> {
                let (bw, bh) = spec.block_dims(idx);
                let decoded = decode_float_block(block, bw, bh, spec, endian)?;
                if spec.tiled {
                    let tx = (idx % tiles_x) * spec.tile_w;
                    let ty = (idx / tiles_x) * spec.tile_h;
                    let copy_w = spec.tile_w.min(spec.width.saturating_sub(tx));
                    let copy_h = spec.tile_h.min(spec.height.saturating_sub(ty));
                    for row in 0..copy_h {
                        let exp_off = ((ty + row) * spec.width + tx) * pixel_bytes;
                        let dec_off = row * spec.tile_w * pixel_bytes;
                        if decoded[dec_off..dec_off + copy_w * pixel_bytes]
                            != bytes[exp_off..exp_off + copy_w * pixel_bytes]
                        {
                            return Ok(false);
                        }
                    }
                } else {
                    let y0 = idx * spec.rows_per_strip;
                    let exp_off = y0 * spec.width * pixel_bytes;
                    let copy_len = bh * spec.width * pixel_bytes;
                    if decoded[..copy_len] != bytes[exp_off..exp_off + copy_len] {
                        return Ok(false);
                    }
                }
                Ok(true)
            };
            #[cfg(not(target_arch = "wasm32"))]
            let results: Vec<bool> = ifd
                .blocks
                .par_iter()
                .enumerate()
                .map(check_block)
                .collect::<Result<Vec<_>, Error>>()?;
            #[cfg(target_arch = "wasm32")]
            let results: Vec<bool> = ifd
                .blocks
                .iter()
                .enumerate()
                .map(check_block)
                .collect::<Result<Vec<_>, Error>>()?;
            Ok(results.into_iter().all(|ok| ok))
        }
    }
}

fn decode_ifd_raster(ifd: &RawIfd, spec: ImageSpec, endian: Endian) -> Result<DecodedRaster, Error> {
    if spec.is_integer_raw() {
        #[cfg(not(target_arch = "wasm32"))]
        let decoded_blocks: Vec<Vec<u16>> = ifd
            .blocks
            .par_iter()
            .enumerate()
            .map(|(idx, block)| {
                let (bw, bh) = spec.block_dims(idx);
                decode_int_block(block, bw, bh, spec, endian)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        #[cfg(target_arch = "wasm32")]
        let decoded_blocks: Vec<Vec<u16>> = ifd
            .blocks
            .iter()
            .enumerate()
            .map(|(idx, block)| {
                let (bw, bh) = spec.block_dims(idx);
                decode_int_block(block, bw, bh, spec, endian)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let spp = spec.samples_per_pixel;
        let mut samples = vec![0u16; spec.width * spec.height * spp];
        if spec.tiled {
            let tiles_x = spec.width.div_ceil(spec.tile_w);
            for (idx, tile) in decoded_blocks.iter().enumerate() {
                let tx = (idx % tiles_x) * spec.tile_w;
                let ty = (idx / tiles_x) * spec.tile_h;
                let copy_w = spec.tile_w.min(spec.width.saturating_sub(tx));
                let copy_h = spec.tile_h.min(spec.height.saturating_sub(ty));
                for row in 0..copy_h {
                    let dst_off = ((ty + row) * spec.width + tx) * spp;
                    let src_off = row * spec.tile_w * spp;
                    samples[dst_off..dst_off + copy_w * spp]
                        .copy_from_slice(&tile[src_off..src_off + copy_w * spp]);
                }
            }
        } else {
            let mut dst_row = 0usize;
            for (idx, strip) in decoded_blocks.iter().enumerate() {
                let (_, bh) = spec.block_dims(idx);
                let dst_off = dst_row * spec.width * spp;
                let copy_len = bh * spec.width * spp;
                samples[dst_off..dst_off + copy_len].copy_from_slice(&strip[..copy_len]);
                dst_row += bh;
            }
        }
        return Ok(DecodedRaster::Int {
            width: spec.width,
            height: spec.height,
            spp,
            samples,
        });
    }

    if spec.is_float_raw() {
        let bps_bytes = usize::from(spec.bits_per_sample / 8);
        let pixel_bytes = spec.samples_per_pixel * bps_bytes;
        #[cfg(not(target_arch = "wasm32"))]
        let decoded_blocks: Vec<Vec<u8>> = ifd
            .blocks
            .par_iter()
            .enumerate()
            .map(|(idx, block)| {
                let (bw, bh) = spec.block_dims(idx);
                decode_float_block(block, bw, bh, spec, endian)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        #[cfg(target_arch = "wasm32")]
        let decoded_blocks: Vec<Vec<u8>> = ifd
            .blocks
            .iter()
            .enumerate()
            .map(|(idx, block)| {
                let (bw, bh) = spec.block_dims(idx);
                decode_float_block(block, bw, bh, spec, endian)
            })
            .collect::<Result<Vec<_>, Error>>()?;

        let mut bytes = vec![0u8; spec.width * spec.height * pixel_bytes];
        if spec.tiled {
            let tiles_x = spec.width.div_ceil(spec.tile_w);
            for (idx, tile) in decoded_blocks.iter().enumerate() {
                let tx = (idx % tiles_x) * spec.tile_w;
                let ty = (idx / tiles_x) * spec.tile_h;
                let copy_w = spec.tile_w.min(spec.width.saturating_sub(tx));
                let copy_h = spec.tile_h.min(spec.height.saturating_sub(ty));
                for row in 0..copy_h {
                    let dst_off = ((ty + row) * spec.width + tx) * pixel_bytes;
                    let src_off = row * spec.tile_w * pixel_bytes;
                    bytes[dst_off..dst_off + copy_w * pixel_bytes]
                        .copy_from_slice(&tile[src_off..src_off + copy_w * pixel_bytes]);
                }
            }
        } else {
            let mut dst_row = 0usize;
            for (idx, strip) in decoded_blocks.iter().enumerate() {
                let (_, bh) = spec.block_dims(idx);
                let dst_off = dst_row * spec.width * pixel_bytes;
                let copy_len = bh * spec.width * pixel_bytes;
                bytes[dst_off..dst_off + copy_len].copy_from_slice(&strip[..copy_len]);
                dst_row += bh;
            }
        }
        return Ok(DecodedRaster::Float {
            width: spec.width,
            height: spec.height,
            spp: spec.samples_per_pixel,
            bps: spec.bits_per_sample,
            bytes,
        });
    }

    Err(Error::Unsupported("unsupported IFD sample format"))
}

/// Extract tile `(tx_idx, ty_idx)` from a full row-major integer raster, edge-extending
/// out-of-bounds pixels by replicating the last valid sample (minimizes edge residuals!).
fn extract_int_tile(
    raster: &[u16],
    width: usize,
    height: usize,
    spp: usize,
    tile_w: usize,
    tile_h: usize,
    tx_idx: usize,
    ty_idx: usize,
) -> Vec<u16> {
    let mut tile = vec![0u16; tile_w * tile_h * spp];
    let x0 = tx_idx * tile_w;
    let y0 = ty_idx * tile_h;
    for r in 0..tile_h {
        let sy = (y0 + r).min(height - 1);
        for c in 0..tile_w {
            let sx = (x0 + c).min(width - 1);
            let src = (sy * width + sx) * spp;
            let dst = (r * tile_w + c) * spp;
            tile[dst..dst + spp].copy_from_slice(&raster[src..src + spp]);
        }
    }
    tile
}

fn extract_float_tile(
    raster: &[u8],
    width: usize,
    height: usize,
    pixel_bytes: usize,
    tile_w: usize,
    tile_h: usize,
    tx_idx: usize,
    ty_idx: usize,
) -> Vec<u8> {
    let mut tile = vec![0u8; tile_w * tile_h * pixel_bytes];
    let x0 = tx_idx * tile_w;
    let y0 = ty_idx * tile_h;
    for r in 0..tile_h {
        let sy = (y0 + r).min(height - 1);
        for c in 0..tile_w {
            let sx = (x0 + c).min(width - 1);
            let src = (sy * width + sx) * pixel_bytes;
            let dst = (r * tile_w + c) * pixel_bytes;
            tile[dst..dst + pixel_bytes].copy_from_slice(&raster[src..src + pixel_bytes]);
        }
    }
    tile
}

struct EncodedCandidate {
    codec: DngCodec,
    compression: u32,
    predictor: Option<u16>,
    tiled: bool,
    tile_w: usize,
    tile_h: usize,
    rows_per_strip: usize,
    blocks: Vec<Vec<u8>>,
}

impl EncodedCandidate {
    fn total_bytes(&self) -> usize {
        // Payload bytes plus 8 bytes per block for offset+count tables.
        self.blocks.iter().map(Vec::len).sum::<usize>() + self.blocks.len() * 8
    }
}

fn choose_tile_dims(spec: ImageSpec, allow_retile: bool) -> (usize, usize) {
    if spec.tiled && !allow_retile {
        return (spec.tile_w, spec.tile_h);
    }
    // DNG spec recommends tile dimensions be multiples of 16 (and multiples of CFA repeat dim).
    let align_x = (16usize).max(spec.cfa_repeat_cols);
    let align_y = (16usize).max(spec.cfa_repeat_rows);
    let round_up = |v: usize, a: usize| v.div_ceil(a) * a;

    // Pick 256×256 for standard DNGs, or single-tile when image is already small (<= 512×512).
    let target_w = if spec.width <= 512 {
        round_up(spec.width, align_x)
    } else {
        round_up(256, align_x)
    };
    let target_h = if spec.height <= 512 {
        round_up(spec.height, align_y)
    } else {
        round_up(256, align_y)
    };
    (target_w, target_h)
}

/// Probe candidate SOF3 tile dimensions on a small center crop so large 12MP–48MP DNGs only
/// run full-image parallel encoding once for the winning tile geometry.
fn probe_best_ljpeg_tile_dims(
    samples: &[u16],
    spec: ImageSpec,
    candidates: &[(usize, usize)],
) -> (usize, usize) {
    if candidates.len() <= 1 || spec.width < 1024 || spec.height < 1024 {
        return candidates[0];
    }
    let crop_w = 512usize.min(spec.width) & !1;
    let crop_h = 512usize.min(spec.height) & !1;
    let x0 = ((spec.width - crop_w) / 2) & !1;
    let y0 = ((spec.height - crop_h) / 2) & !1;
    let spp = spec.samples_per_pixel;
    let mut crop = vec![0u16; crop_w * crop_h * spp];
    for r in 0..crop_h {
        let src = ((y0 + r) * spec.width + x0) * spp;
        let dst = r * crop_w * spp;
        crop[dst..dst + crop_w * spp].copy_from_slice(&samples[src..src + crop_w * spp]);
    }
    let mut probe_spec = spec;
    probe_spec.width = crop_w;
    probe_spec.height = crop_h;

    let mut best_dims = candidates[0];
    let mut best_est = f64::INFINITY;
    for &(tw, th) in candidates {
        let pw = tw.min(crop_w);
        let ph = th.min(crop_h);
        if let Ok(cand) = encode_int_ljpeg_tiled(&crop, probe_spec, pw, ph) {
            // Scale bytes-per-pixel by full tiled padded area (accounts for edge padding & DHTs).
            let padded_area =
                (spec.width.div_ceil(tw) * tw) as f64 * (spec.height.div_ceil(th) * th) as f64;
            let bpp = cand.total_bytes() as f64 / (crop_w * crop_h) as f64;
            let est = bpp * padded_area;
            if est < best_est {
                best_est = est;
                best_dims = (tw, th);
            }
        }
    }
    best_dims
}

fn encode_int_ljpeg_tiled(
    samples: &[u16],
    spec: ImageSpec,
    tile_w: usize,
    tile_h: usize,
) -> Result<EncodedCandidate, Error> {
    let tiles_x = spec.width.div_ceil(tile_w);
    let tiles_y = spec.height.div_ceil(tile_h);
    let total_tiles = tiles_x * tiles_y;
    let is_cfa = spec.is_cfa();
    let precision = spec.bits_per_sample as u8;

    #[cfg(not(target_arch = "wasm32"))]
    let blocks: Vec<Vec<u8>> = (0..total_tiles)
        .into_par_iter()
        .map(|idx| {
            let tx = idx % tiles_x;
            let ty = idx / tiles_x;
            let tile = extract_int_tile(
                samples,
                spec.width,
                spec.height,
                spec.samples_per_pixel,
                tile_w,
                tile_h,
                tx,
                ty,
            );
            ljpeg::encode_dng_tile(&tile, tile_w, tile_h, spec.samples_per_pixel, precision, is_cfa)
        })
        .collect::<Result<Vec<_>, Error>>()?;

    #[cfg(target_arch = "wasm32")]
    let blocks: Vec<Vec<u8>> = (0..total_tiles)
        .map(|idx| {
            let tx = idx % tiles_x;
            let ty = idx / tiles_x;
            let tile = extract_int_tile(
                samples,
                spec.width,
                spec.height,
                spec.samples_per_pixel,
                tile_w,
                tile_h,
                tx,
                ty,
            );
            ljpeg::encode_dng_tile(&tile, tile_w, tile_h, spec.samples_per_pixel, precision, is_cfa)
        })
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(EncodedCandidate {
        codec: DngCodec::LosslessJpeg,
        compression: COMP_JPEG,
        predictor: None,
        tiled: true,
        tile_w,
        tile_h,
        rows_per_strip: 0,
        blocks,
    })
}

fn encode_int_deflate_tiled(
    samples: &[u16],
    spec: ImageSpec,
    endian: Endian,
    tile_w: usize,
    tile_h: usize,
    predictor: u16,
) -> Result<EncodedCandidate, Error> {
    let tiles_x = spec.width.div_ceil(tile_w);
    let tiles_y = spec.height.div_ceil(tile_h);
    let total_tiles = tiles_x * tiles_y;

    let encode_one = |idx: usize| -> Result<Vec<u8>, Error> {
        let tx = idx % tiles_x;
        let ty = idx / tiles_x;
        let tile = extract_int_tile(
            samples,
            spec.width,
            spec.height,
            spec.samples_per_pixel,
            tile_w,
            tile_h,
            tx,
            ty,
        );
        let packed = packed::pack_integer_samples(
            &tile,
            tile_w,
            tile_h,
            spec.samples_per_pixel,
            spec.bits_per_sample,
            endian.little,
        )?;
        let to_deflate = if predictor == 2 {
            packed::predict_horizontal_int(
                &packed,
                tile_w,
                tile_h,
                spec.samples_per_pixel,
                spec.bits_per_sample,
                endian.little,
            )?
        } else {
            packed
        };
        Ok(deflate::compress(&to_deflate))
    };

    #[cfg(not(target_arch = "wasm32"))]
    let blocks = (0..total_tiles)
        .into_par_iter()
        .map(encode_one)
        .collect::<Result<Vec<_>, Error>>()?;

    #[cfg(target_arch = "wasm32")]
    let blocks = (0..total_tiles)
        .map(encode_one)
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(EncodedCandidate {
        codec: DngCodec::Deflate,
        compression: COMP_DEFLATE,
        predictor: Some(predictor),
        tiled: true,
        tile_w,
        tile_h,
        rows_per_strip: 0,
        blocks,
    })
}

fn encode_float_deflate_tiled(
    bytes: &[u8],
    spec: ImageSpec,
    endian: Endian,
    tile_w: usize,
    tile_h: usize,
    predictor: u16,
) -> Result<EncodedCandidate, Error> {
    let bps_bytes = usize::from(spec.bits_per_sample / 8);
    let pixel_bytes = spec.samples_per_pixel * bps_bytes;
    let tiles_x = spec.width.div_ceil(tile_w);
    let tiles_y = spec.height.div_ceil(tile_h);
    let total_tiles = tiles_x * tiles_y;

    let encode_one = |idx: usize| -> Result<Vec<u8>, Error> {
        let tx = idx % tiles_x;
        let ty = idx / tiles_x;
        let tile = extract_float_tile(bytes, spec.width, spec.height, pixel_bytes, tile_w, tile_h, tx, ty);
        let to_deflate = match predictor {
            3 => packed::predict_floating_point(
                &tile,
                tile_w,
                tile_h,
                spec.samples_per_pixel,
                spec.bits_per_sample,
                endian.little,
                1,
            )?,
            34894 => packed::predict_floating_point(
                &tile,
                tile_w,
                tile_h,
                spec.samples_per_pixel,
                spec.bits_per_sample,
                endian.little,
                2,
            )?,
            34895 => packed::predict_floating_point(
                &tile,
                tile_w,
                tile_h,
                spec.samples_per_pixel,
                spec.bits_per_sample,
                endian.little,
                4,
            )?,
            _ => tile,
        };
        Ok(deflate::compress(&to_deflate))
    };

    #[cfg(not(target_arch = "wasm32"))]
    let blocks = (0..total_tiles)
        .into_par_iter()
        .map(encode_one)
        .collect::<Result<Vec<_>, Error>>()?;

    #[cfg(target_arch = "wasm32")]
    let blocks = (0..total_tiles)
        .map(encode_one)
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(EncodedCandidate {
        codec: DngCodec::Deflate,
        compression: COMP_DEFLATE,
        predictor: Some(predictor),
        tiled: true,
        tile_w,
        tile_h,
        rows_per_strip: 0,
        blocks,
    })
}

#[cfg(feature = "jxl")]
fn encode_int_jxl_tiled(
    samples: &[u16],
    spec: ImageSpec,
    tile_w: usize,
    tile_h: usize,
) -> Result<EncodedCandidate, Error> {
    let tiles_x = spec.width.div_ceil(tile_w);
    let tiles_y = spec.height.div_ceil(tile_h);
    let total_tiles = tiles_x * tiles_y;

    let encode_one = |idx: usize| -> Result<Vec<u8>, Error> {
        let tx = idx % tiles_x;
        let ty = idx / tiles_x;
        let tile = extract_int_tile(
            samples,
            spec.width,
            spec.height,
            spec.samples_per_pixel,
            tile_w,
            tile_h,
            tx,
            ty,
        );
        crate::jxl_dng::encode_tile(
            &tile,
            tile_w,
            tile_h,
            spec.samples_per_pixel,
            spec.bits_per_sample,
            spec.is_cfa(),
        )
    };

    #[cfg(not(target_arch = "wasm32"))]
    let blocks = (0..total_tiles)
        .into_par_iter()
        .map(encode_one)
        .collect::<Result<Vec<_>, Error>>()?;

    #[cfg(target_arch = "wasm32")]
    let blocks = (0..total_tiles)
        .map(encode_one)
        .collect::<Result<Vec<_>, Error>>()?;

    Ok(EncodedCandidate {
        codec: DngCodec::JpegXl,
        compression: COMP_JXL,
        predictor: None,
        tiled: true,
        tile_w,
        tile_h,
        rows_per_strip: 0,
        blocks,
    })
}

fn apply_candidate(ifd: &mut RawIfd, cand: EncodedCandidate, endian: Endian) {
    ifd.blocks = cand.blocks;
    ifd.tiled = cand.tiled;
    ifd.set_tag(TagValue {
        id: TAG_COMPRESSION,
        kind: TYPE_SHORT,
        count: 1,
        data: endian.short(cand.compression as u16).to_vec(),
    });
    if let Some(pred) = cand.predictor {
        ifd.set_tag(TagValue {
            id: TAG_PREDICTOR,
            kind: TYPE_SHORT,
            count: 1,
            data: endian.short(pred).to_vec(),
        });
    } else {
        ifd.remove_tag(TAG_PREDICTOR);
    }

    if cand.tiled {
        ifd.remove_tag(TAG_ROWS_PER_STRIP);
        ifd.set_tag(TagValue {
            id: TAG_TILE_WIDTH,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(cand.tile_w as u32).to_vec(),
        });
        ifd.set_tag(TagValue {
            id: TAG_TILE_LENGTH,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(cand.tile_h as u32).to_vec(),
        });
    } else {
        ifd.remove_tag(TAG_TILE_WIDTH);
        ifd.remove_tag(TAG_TILE_LENGTH);
        ifd.set_tag(TagValue {
            id: TAG_ROWS_PER_STRIP,
            kind: TYPE_LONG,
            count: 1,
            data: endian.long(cand.rows_per_strip as u32).to_vec(),
        });
    }
}

struct RecompressTracker {
    ifds_recompressed: usize,
    used_jxl: bool,
    primary_codec: Option<DngCodec>,
    decoded_originals: Vec<(Vec<usize>, DecodedRaster)>,
}

/// Losslessly re-encode a baseline/progressive JPEG preview or thumbnail using `tinyjpeg`
/// (optimal Huffman tables only, preserving identical quantized DCT coefficients, sampling,
/// quantization tables, and APP/COM/ICC/EXIF markers). Returns `Some(smaller)` only after
/// independent `verify_recompression` passes.
fn optimize_lossless_jpeg_blob(blob: &[u8]) -> Option<Vec<u8>> {
    if blob.len() < 128 || blob[0] != 0xFF || blob[1] != 0xD8 || ljpeg::is_lossless_jpeg(blob) {
        return None;
    }
    let limits = tinyjpeg::ReadLimits::default();
    let parsed = tinyjpeg::Jpeg::read(blob, limits).ok()?;
    let mut best: Option<Vec<u8>> = None;
    for cand in [parsed.recompress(), parsed.recompress_luma_bands()]
        .into_iter()
        .flatten()
    {
        if cand.len() < best.as_ref().map_or(blob.len(), Vec::len)
            && parsed.verify_recompression(&cand, limits).is_ok()
        {
            best = Some(cand);
        }
    }
    best
}

fn jpeg_blobs_equivalent(before: &[u8], after: &[u8]) -> bool {
    if before == after {
        return true;
    }
    let limits = tinyjpeg::ReadLimits::default();
    let Ok(a) = tinyjpeg::Jpeg::read(before, limits) else {
        return false;
    };
    let Ok(b) = tinyjpeg::Jpeg::read(after, limits) else {
        return false;
    };
    a.same_quantized_picture(&b)
}

/// Balanced JXL tile dimension `<= 512` (multiple of 16) that minimizes wasted edge padding
/// while splitting `> 512` images into parallel tiles for `rayon`.
fn balanced_jxl_tile_dim(dim: usize) -> usize {
    if dim <= 512 {
        return dim.div_ceil(16) * 16;
    }
    let tiles = dim.div_ceil(512);
    dim.div_ceil(tiles).div_ceil(16) * 16
}

/// Returns `true` when an IFD holds baseline/progressive JPEG preview or auxiliary mask blocks
/// (`Compression = 7` non-SOF3, or `Compression = 34892` used by Apple ProRAW Semantic Masks /
/// HDR Gain Maps), regardless of PhotometricInterpretation (`YCbCr = 6`, `Semantic Mask = 52527`, etc.).
fn is_lossy_jpeg_ifd(ifd: &RawIfd, endian: Endian) -> bool {
    if ifd.blocks.is_empty() {
        return false;
    }
    let comp = ifd.int(TAG_COMPRESSION, endian, COMP_NONE);
    comp == COMP_LOSSY_JPEG
        || (comp == COMP_JPEG && ifd.blocks.first().is_some_and(|b| !ljpeg::is_lossless_jpeg(b)))
}

fn optimize_ifd_tree(
    ifd: &mut RawIfd,
    path: &mut Vec<usize>,
    endian: Endian,
    options: DngOptions,
    tracker: &mut RecompressTracker,
) -> Result<(), Error> {
    // Losslessly optimize embedded JPEGInterchangeFormat thumbnail when present.
    if let Some(thumb) = &ifd.jpeg_interchange {
        if let Some(smaller) = optimize_lossless_jpeg_blob(thumb) {
            ifd.jpeg_interchange = Some(smaller);
            tracker.ifds_recompressed += 1;
        }
    }

    // Check lossy JPEG preview / Apple ProRAW Semantic Mask IFDs BEFORE ImageSpec::from_ifd
    // because those IFDs typically carry Photometric=6 (YCbCr) or 52527 (Semantic Mask).
    if is_lossy_jpeg_ifd(ifd, endian) {
        let mut changed = false;
        for block in &mut ifd.blocks {
            if let Some(smaller) = optimize_lossless_jpeg_blob(block) {
                *block = smaller;
                changed = true;
            }
        }
        if changed {
            tracker.ifds_recompressed += 1;
        }
    } else if let Some(spec) = ImageSpec::from_ifd(ifd, endian) {
        // Keep tiny uncompressed 8-bit RGB preview thumbnails (NewSubfileType == 1) untouched so
        // third-party thumbnail readers expecting raw RGB never break.
        let is_uncompressed_rgb_thumb = ifd.int(TAG_NEW_SUBFILE_TYPE, endian, 0) == 1
            && spec.compression == COMP_NONE
            && spec.photometric == PHOTO_RGB
            && spec.bits_per_sample == 8;

        if !is_uncompressed_rgb_thumb
            && ((spec.is_integer_raw()
                && matches!(
                    spec.compression,
                    COMP_NONE | COMP_JPEG | COMP_DEFLATE | COMP_LEGACY_DEFLATE | COMP_JXL
                ))
                || (spec.is_float_raw()
                    && matches!(spec.compression, COMP_NONE | COMP_DEFLATE | COMP_LEGACY_DEFLATE)))
        {
            if let Ok(raster) = decode_ifd_raster(ifd, spec, endian) {
                let original_size: usize =
                    ifd.blocks.iter().map(Vec::len).sum::<usize>() + ifd.blocks.len() * 8;
                let (tile_w, tile_h) = choose_tile_dims(spec, options.allow_retile);
                let mut best: Option<EncodedCandidate> = None;
                let mut consider = |cand: EncodedCandidate| {
                    if cand.total_bytes() < original_size
                        && best
                            .as_ref()
                            .is_none_or(|b| cand.total_bytes() < b.total_bytes())
                    {
                        best = Some(cand);
                    }
                };

                match &raster {
                    DecodedRaster::Int { samples, .. } => {
                        // Candidate 1: Universal DNG Lossless JPEG (SOF3).
                        // For >= 1024px images, probe tile dims on a center 512x512 crop first so
                        // we only run full-image parallel encoding ONCE for the best tile size!
                        let mut ljpeg_dims = vec![(tile_w, tile_h)];
                        if spec.width >= 1024 && spec.height >= 1024 && !ljpeg_dims.contains(&(512, 512)) {
                            ljpeg_dims.push((512, 512));
                        }
                        if spec.tiled
                            && options.allow_retile
                            && spec.tile_w >= 64
                            && spec.tile_h >= 64
                            && !ljpeg_dims.contains(&(spec.tile_w, spec.tile_h))
                        {
                            ljpeg_dims.push((spec.tile_w, spec.tile_h));
                        }
                        let (best_tw, best_th) =
                            probe_best_ljpeg_tile_dims(samples, spec, &ljpeg_dims);
                        if let Ok(cand) = encode_int_ljpeg_tiled(samples, spec, best_tw, best_th) {
                            consider(cand);
                        }

                        // Candidate 2: TIFF Deflate (+ Predictor 2) for non-CFA 8/16-bit IFDs
                        // (e.g. Apple HDR Gain Map 8-bit masks or smooth LinearRaw).
                        if !spec.is_cfa() && matches!(spec.bits_per_sample, 8 | 16) {
                            if let Ok(cand) = encode_int_deflate_tiled(samples, spec, endian, tile_w, tile_h, 2) {
                                consider(cand);
                            }
                            if let Ok(cand) = encode_int_deflate_tiled(samples, spec, endian, tile_w, tile_h, 1) {
                                consider(cand);
                            }
                        }

                        // Candidate 3: DNG 1.7 JPEG XL Lossless (Compression = 52546), when enabled.
                        #[cfg(feature = "jxl")]
                        if matches!(options.mode, DngCompressionMode::ModernJxl)
                            && matches!(spec.samples_per_pixel, 1 | 3)
                        {
                            let jxl_w = balanced_jxl_tile_dim(spec.width);
                            let jxl_h = balanced_jxl_tile_dim(spec.height);
                            if let Ok(cand) = encode_int_jxl_tiled(samples, spec, jxl_w, jxl_h) {
                                consider(cand);
                            }
                        }
                    }
                    DecodedRaster::Float { bytes, .. } => {
                        // Floating-point DNG (HDR merges / float CFA): race Deflate with Predictor
                        // 3 (1x), 34894 (2x, ideal for Bayer float), 34895 (4x), and 1 (raw).
                        let float_preds: &[u16] = if spec.is_cfa() {
                            &[34894, 3, 34895, 1]
                        } else {
                            &[3, 34894, 1]
                        };
                        for &pred in float_preds {
                            if let Ok(cand) = encode_float_deflate_tiled(bytes, spec, endian, tile_w, tile_h, pred) {
                                consider(cand);
                            }
                        }
                    }
                }

                if let Some(winner) = best {
                    let codec = winner.codec;
                    if codec == DngCodec::JpegXl {
                        tracker.used_jxl = true;
                    }
                    // Record primary codec from the full-res RAW IFD (NewSubfileType == 0) or first IFD.
                    if ifd.int(TAG_NEW_SUBFILE_TYPE, endian, 0) == 0 || tracker.primary_codec.is_none() {
                        tracker.primary_codec = Some(codec);
                    }
                    apply_candidate(ifd, winner, endian);
                    tracker.ifds_recompressed += 1;
                    tracker.decoded_originals.push((path.clone(), raster));
                }
            }
        }
    }

    for (idx, sub) in ifd.sub_ifds.iter_mut().enumerate() {
        path.push(idx);
        optimize_ifd_tree(sub, path, endian, options, tracker)?;
        path.pop();
    }
    Ok(())
}

fn strip_tag_recursive(ifds: &mut [RawIfd], tag_id: u16) {
    for ifd in ifds {
        ifd.remove_tag(tag_id);
        strip_tag_recursive(&mut ifd.sub_ifds, tag_id);
    }
}

fn lookup_ifd<'a>(doc: &'a DngFile, path: &[usize]) -> Option<&'a RawIfd> {
    let (&root, rest) = path.split_first()?;
    let mut cur = doc.ifds.get(root)?;
    for &idx in rest {
        cur = cur.sub_ifds.get(idx)?;
    }
    Some(cur)
}

/// Lightweight metadata-only snapshot of an IFD tree (omits large RAW sensor blocks so
/// `recompress` avoids cloning tens of megabytes of original pixel data).
struct IfdMetaSnapshot {
    tags: Vec<TagValue>,
    jpeg_interchange: Option<Vec<u8>>,
    lossy_jpeg_blocks: Option<Vec<Vec<u8>>>,
    sub_ifds: Vec<IfdMetaSnapshot>,
    exif_ifd: Option<Box<IfdMetaSnapshot>>,
    gps_ifd: Option<Box<IfdMetaSnapshot>>,
    interop_ifd: Option<Box<IfdMetaSnapshot>>,
}

impl IfdMetaSnapshot {
    fn capture(ifd: &RawIfd, endian: Endian) -> Self {
        let tags = non_layout_tags(ifd).into_iter().cloned().collect();
        let lossy_jpeg_blocks = is_lossy_jpeg_ifd(ifd, endian).then(|| ifd.blocks.clone());
        Self {
            tags,
            jpeg_interchange: ifd.jpeg_interchange.clone(),
            lossy_jpeg_blocks,
            sub_ifds: ifd
                .sub_ifds
                .iter()
                .map(|sub| Self::capture(sub, endian))
                .collect(),
            exif_ifd: ifd
                .exif_ifd
                .as_ref()
                .map(|child| Box::new(Self::capture(child, endian))),
            gps_ifd: ifd
                .gps_ifd
                .as_ref()
                .map(|child| Box::new(Self::capture(child, endian))),
            interop_ifd: ifd
                .interop_ifd
                .as_ref()
                .map(|child| Box::new(Self::capture(child, endian))),
        }
    }

    fn matches(&self, after: &RawIfd) -> bool {
        let after_tags = non_layout_tags(after);
        if self.tags.len() != after_tags.len()
            || self
                .tags
                .iter()
                .zip(after_tags)
                .any(|(b, a)| b != a)
        {
            return false;
        }
        match (&self.jpeg_interchange, &after.jpeg_interchange) {
            (Some(b), Some(a)) => {
                if !jpeg_blobs_equivalent(b, a) {
                    return false;
                }
            }
            (None, None) => {}
            _ => return false,
        }
        if let Some(before_blocks) = &self.lossy_jpeg_blocks {
            if before_blocks.len() != after.blocks.len() {
                return false;
            }
            if before_blocks != &after.blocks {
                for (b, a) in before_blocks.iter().zip(&after.blocks) {
                    if !jpeg_blobs_equivalent(b, a) {
                        return false;
                    }
                }
            }
        }
        if self.sub_ifds.len() != after.sub_ifds.len() {
            return false;
        }
        for (b, a) in self.sub_ifds.iter().zip(&after.sub_ifds) {
            if !b.matches(a) {
                return false;
            }
        }
        let opt_match = |b: &Option<Box<IfdMetaSnapshot>>, a: &Option<Box<RawIfd>>| match (b, a) {
            (Some(b), Some(a)) => b.matches(a),
            (None, None) => true,
            _ => false,
        };
        opt_match(&self.exif_ifd, &after.exif_ifd)
            && opt_match(&self.gps_ifd, &after.gps_ifd)
            && opt_match(&self.interop_ifd, &after.interop_ifd)
    }
}

fn non_layout_tags(ifd: &RawIfd) -> Vec<&TagValue> {
    let mut tags: Vec<&TagValue> = ifd
        .tags
        .iter()
        .filter(|t| {
            !matches!(
                t.id,
                TAG_COMPRESSION
                    | TAG_PREDICTOR
                    | TAG_ROWS_PER_STRIP
                    | TAG_TILE_WIDTH
                    | TAG_TILE_LENGTH
                    | TAG_DNG_VERSION
                    | TAG_DNG_BACKWARD_VERSION
                    | TAG_NEW_RAW_IMAGE_DIGEST
            )
        })
        .collect();
    tags.sort_by_key(|t| t.id);
    tags
}

fn metadata_trees_match(before: &RawIfd, after: &RawIfd) -> bool {
    if non_layout_tags(before) != non_layout_tags(after) {
        return false;
    }
    match (&before.jpeg_interchange, &after.jpeg_interchange) {
        (Some(b), Some(a)) => {
            if !jpeg_blobs_equivalent(b, a) {
                return false;
            }
        }
        (None, None) => {}
        _ => return false,
    }
    // If a non-SOF3 JPEG preview IFD was losslessly Huffman-recompressed, confirm every block's
    // quantized DCT coefficients match identically.
    if before.blocks.len() == after.blocks.len()
        && before.blocks != after.blocks
        && before.blocks.first().is_some_and(|b| b.len() >= 2 && b[0] == 0xFF && b[1] == 0xD8 && !ljpeg::is_lossless_jpeg(b))
    {
        for (b, a) in before.blocks.iter().zip(&after.blocks) {
            if !jpeg_blobs_equivalent(b, a) {
                return false;
            }
        }
    }
    if before.sub_ifds.len() != after.sub_ifds.len() {
        return false;
    }
    for (b, a) in before.sub_ifds.iter().zip(&after.sub_ifds) {
        if !metadata_trees_match(b, a) {
            return false;
        }
    }
    let opt_match = |b: &Option<Box<RawIfd>>, a: &Option<Box<RawIfd>>| match (b, a) {
        (Some(b), Some(a)) => metadata_trees_match(b, a),
        (None, None) => true,
        _ => false,
    };
    opt_match(&before.exif_ifd, &after.exif_ifd)
        && opt_match(&before.gps_ifd, &after.gps_ifd)
        && opt_match(&before.interop_ifd, &after.interop_ifd)
}

/// Inspect a DNG file without decoding pixel data.
pub fn inspect(input: &[u8]) -> Result<DngInfo, Error> {
    let doc = DngFile::parse(input)?;
    if !doc.is_dng() {
        return Err(Error::Invalid("TIFF file does not carry DNGVersion tag (50706)"));
    }
    let ifd0 = &doc.ifds[0];
    let make = ifd0.tag(TAG_MAKE).and_then(TagValue::as_ascii);
    let model = ifd0
        .tag(TAG_UNIQUE_CAMERA_MODEL)
        .or_else(|| ifd0.tag(TAG_MODEL))
        .and_then(TagValue::as_ascii);
    let has_gain_map = |ifd: &RawIfd| -> bool {
        ifd.tag(TAG_PROFILE_GAIN_TABLE_MAP).is_some()
            || ifd
                .sub_ifds
                .iter()
                .any(|sub| sub.tag(TAG_PROFILE_GAIN_TABLE_MAP).is_some())
    };
    let is_apple_proraw = has_gain_map(ifd0)
        || make
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case("Apple"));

    // Locate the full-resolution RAW IFD (NewSubfileType == 0, CFA or LinearRaw preferred).
    let mut primary = None;
    let mut stack: Vec<&RawIfd> = doc.ifds.iter().collect();
    while let Some(ifd) = stack.pop() {
        if let Some(spec) = ImageSpec::from_ifd(ifd, doc.endian) {
            let subfile_type = ifd.int(TAG_NEW_SUBFILE_TYPE, doc.endian, 0);
            if subfile_type == 0
                && matches!(spec.photometric, PHOTO_CFA | PHOTO_LINEAR_RAW)
            {
                primary = Some(spec);
                break;
            }
            if primary.is_none() && subfile_type == 0 {
                primary = Some(spec);
            }
        }
        for sub in &ifd.sub_ifds {
            stack.push(sub);
        }
    }

    let spec = primary.ok_or(Error::Invalid("DNG has no readable full-resolution image IFD"))?;
    Ok(DngInfo {
        dng_version: doc.dng_version().unwrap_or([1, 4, 0, 0]),
        width: spec.width as u32,
        height: spec.height as u32,
        bits_per_sample: spec.bits_per_sample,
        samples_per_pixel: spec.samples_per_pixel as u16,
        photometric: spec.photometric,
        compression: spec.compression,
        is_float: spec.is_float_raw(),
        is_apple_proraw,
        make,
        model,
        sub_ifd_count: ifd0.sub_ifds.len(),
    })
}

/// Losslessly recompress a DNG / Apple ProRAW file while preserving every sensor sample and all
/// DNG/EXIF/XMP/ICC/Apple ProRAW metadata tags.
///
/// Returns `Ok(None)` when the input is already optimally compressed (no smaller verified output).
pub fn recompress(input: &[u8], options: DngOptions) -> Result<Option<DngOutput>, Error> {
    let mut working = DngFile::parse(input)?;
    if !working.is_dng() {
        return Err(Error::Invalid("input is not a DNG file (missing DNGVersion tag 50706)"));
    }
    let _ = collect_pinned_makernotes(&working.ifds, working.endian)?;

    let orig_endian = working.endian;
    let orig_ifd_count = working.ifds.len();
    let meta_snapshots: Vec<IfdMetaSnapshot> = working
        .ifds
        .iter()
        .map(|ifd| IfdMetaSnapshot::capture(ifd, orig_endian))
        .collect();

    let mut tracker = RecompressTracker {
        ifds_recompressed: 0,
        used_jxl: false,
        primary_codec: None,
        decoded_originals: Vec::new(),
    };

    for root_idx in 0..working.ifds.len() {
        let mut path = vec![root_idx];
        optimize_ifd_tree(&mut working.ifds[root_idx], &mut path, working.endian, options, &mut tracker)?;
    }

    if tracker.ifds_recompressed == 0 {
        return Ok(None);
    }

    // `NewRawImageDigest` (tag 51111) hashes the file's storage tile/strip blocks directly
    // (per DNG 1.4+). Dropping a stale digest when RAW blocks or tiling change prevents false
    // corruption warnings in Lightroom's DNG validator, while `RawImageDigest` (50972, pure
    // decoded row-scan pixel MD5) remains valid and is preserved verbatim.
    if !tracker.decoded_originals.is_empty() {
        strip_tag_recursive(&mut working.ifds, TAG_NEW_RAW_IMAGE_DIGEST);
    }

    // If DNG 1.7 JXL compression (52546) was chosen for any IFD, ensure DNGVersion and
    // DNGBackwardVersion are at least 1.7.0.0 per the Adobe DNG 1.7 specification.
    if tracker.used_jxl {
        let ver = working.dng_version().unwrap_or([1, 4, 0, 0]);
        if ver < [1, 7, 0, 0] {
            working.ifds[0].set_tag(TagValue {
                id: TAG_DNG_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 7, 0, 0],
            });
        }
        let back = working.ifds[0]
            .tag(TAG_DNG_BACKWARD_VERSION)
            .and_then(|t| (t.data.len() >= 4).then(|| [t.data[0], t.data[1], t.data[2], t.data[3]]))
            .unwrap_or([1, 4, 0, 0]);
        if back < [1, 7, 0, 0] {
            working.ifds[0].set_tag(TagValue {
                id: TAG_DNG_BACKWARD_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 7, 0, 0],
            });
        }
    }

    let output_bytes = working.serialize()?;
    // Release the working IFD tree before parsing the output back for round-trip verification.
    drop(working);
    if output_bytes.len() >= input.len() {
        return Ok(None);
    }

    // Mandatory full round-trip verification: re-parse output, verify EVERY metadata tag across
    // EVERY IFD/SubIFD/Exif/GPS, and stream-verify EVERY recompressed tile/strip bit-exactly!
    let verified_doc = DngFile::parse(&output_bytes)?;
    if verified_doc.endian != orig_endian || verified_doc.ifds.len() != orig_ifd_count {
        return Err(Error::Invalid("round-trip DNG structure mismatch"));
    }
    for (snap, after) in meta_snapshots.iter().zip(&verified_doc.ifds) {
        if !snap.matches(after) {
            return Err(Error::Invalid("round-trip DNG metadata mismatch"));
        }
    }
    for (path, expected_raster) in &tracker.decoded_originals {
        let after_ifd = lookup_ifd(&verified_doc, path)
            .ok_or(Error::Invalid("missing recompressed IFD after round-trip"))?;
        let after_spec = ImageSpec::from_ifd(after_ifd, verified_doc.endian)
            .ok_or(Error::Invalid("invalid recompressed IFD spec after round-trip"))?;
        if !verify_ifd_matches_raster(after_ifd, after_spec, verified_doc.endian, expected_raster)? {
            return Err(Error::Invalid("round-trip DNG sample mismatch"));
        }
    }

    Ok(Some(DngOutput {
        bytes: output_bytes,
        codec: tracker.primary_codec.unwrap_or(DngCodec::LosslessJpeg),
        ifds_recompressed: tracker.ifds_recompressed,
    }))
}

/// Independently verify that two DNG files have identical metadata trees and sample-identical
/// sensor rasters across every image IFD and SubIFD.
pub fn verify_same_samples_and_metadata(before: &[u8], after: &[u8]) -> Result<bool, Error> {
    let b_doc = DngFile::parse(before)?;
    let a_doc = DngFile::parse(after)?;
    if b_doc.endian != a_doc.endian || b_doc.ifds.len() != a_doc.ifds.len() {
        return Ok(false);
    }
    for (b, a) in b_doc.ifds.iter().zip(&a_doc.ifds) {
        if !metadata_trees_match(b, a) {
            return Ok(false);
        }
        if !verify_ifd_rasters_match(b, a, b_doc.endian)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn verify_ifd_rasters_match(before: &RawIfd, after: &RawIfd, endian: Endian) -> Result<bool, Error> {
    if is_lossy_jpeg_ifd(before, endian) {
        if before.blocks.len() != after.blocks.len() {
            return Ok(false);
        }
        for (b, a) in before.blocks.iter().zip(&after.blocks) {
            if !jpeg_blobs_equivalent(b, a) {
                return Ok(false);
            }
        }
    } else if let (Some(b_spec), Some(a_spec)) = (
        ImageSpec::from_ifd(before, endian),
        ImageSpec::from_ifd(after, endian),
    ) {
        let br = decode_ifd_raster(before, b_spec, endian)?;
        let ar = decode_ifd_raster(after, a_spec, endian)?;
        if br != ar {
            return Ok(false);
        }
    } else if before.blocks != after.blocks {
        return Ok(false);
    }
    for (b, a) in before.sub_ifds.iter().zip(&after.sub_ifds) {
        if !verify_ifd_rasters_match(b, a, endian)? {
            return Ok(false);
        }
    }
    Ok(true)
}
