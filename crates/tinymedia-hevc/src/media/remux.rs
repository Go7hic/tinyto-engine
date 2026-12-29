//! Pure-Rust ISO-BMFF (MP4/MOV) reader for extracting display rotation,
//! passthrough audio tracks, and `udta` metadata from a source container.

use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

use super::mp4::{AudioTrack, ContainerMetadata, EditListEntry};
use crate::{EncodeError, Rotation};

/// Timing & container structure summary read cheaply from `moov` (without touching `mdat`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceTiming {
    /// Video track `stts` has variable frame durations (VFR) or is missing/empty.
    pub video_vfr: bool,
    /// Video track carries an edit list (`edts/elst`) with empty edits, multiple segments,
    /// or non-unit playback rate that a constant-rate Y4M pipe cannot represent.
    pub video_has_edit_list: bool,
    /// An audio track carries an edit list that cannot be faithfully remuxed (e.g. non-unit rate
    /// or missing movie timescale).
    pub audio_has_unsupported_edit_list: bool,
    /// Container carries a timed metadata track (`meta` handler).
    pub has_timed_metadata: bool,
    /// Container carries an editing timecode track (`tmcd` handler).
    pub has_timecode_tracks: bool,
    /// Container carries an embedded subtitle, text, or closed-caption track
    /// (`sbtl`, `text`, `clcp`, `subt`, or `subp` handler).
    pub has_subtitle_tracks: bool,
    /// Number of independent video (`vide`) tracks (excluding 1-frame attached cover pictures).
    pub video_tracks: usize,
    /// Container carries at least one non-AAC audio track (e.g., ALAC or PCM).
    pub has_non_aac_audio: bool,
    /// Maximum audio channel count declared across `soun` tracks (`0` if no audio or unknown).
    pub max_audio_channels: u16,
    /// Primary video track declares a non-square pixel aspect ratio (`pasp` with hSpacing != vSpacing).
    pub has_non_square_pasp: bool,
}

#[derive(Clone, Copy, Debug)]
struct Atom {
    kind: [u8; 4],
    start: usize,
    payload_start: usize,
    end: usize,
}

fn parse_atoms(data: &[u8], mut offset: usize, limit: usize) -> Vec<Atom> {
    let mut atoms = Vec::new();
    let limit = limit.min(data.len());
    while limit.saturating_sub(offset) >= 8 {
        let size32 = u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[offset + 4..offset + 8].try_into().unwrap();
        let (header, size) = if size32 == 1 {
            if limit - offset < 16 {
                break;
            }
            let size64 = u64::from_be_bytes(data[offset + 8..offset + 16].try_into().unwrap());
            let Ok(size) = usize::try_from(size64) else { break };
            (16, size)
        } else if size32 == 0 {
            (8, limit - offset)
        } else {
            (8, size32)
        };
        if size < header || size > limit - offset {
            break;
        }
        atoms.push(Atom {
            kind,
            start: offset,
            payload_start: offset + header,
            end: offset + size,
        });
        offset += size;
    }
    atoms
}

fn find_atom(data: &[u8], start: usize, end: usize, kind: &[u8; 4]) -> Option<Atom> {
    parse_atoms(data, start, end)
        .into_iter()
        .find(|atom| &atom.kind == kind)
}

fn read_u16_be(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_be_bytes(bytes.get(offset..offset + 2)?.try_into().ok()?))
}

fn read_u32_be(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

fn read_u64_be(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_be_bytes(bytes.get(offset..offset + 8)?.try_into().ok()?))
}

fn read_i16_be(bytes: &[u8], offset: usize) -> Option<i16> {
    Some(i16::from_be_bytes(bytes.get(offset..offset + 2)?.try_into().ok()?))
}

fn read_i32_be(bytes: &[u8], offset: usize) -> Option<i32> {
    Some(i32::from_be_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

fn read_i64_be(bytes: &[u8], offset: usize) -> Option<i64> {
    Some(i64::from_be_bytes(bytes.get(offset..offset + 8)?.try_into().ok()?))
}

fn parse_mvhd(payload: &[u8]) -> Option<(u64, u64, u32)> {
    let version = *payload.first()?;
    if version == 1 {
        Some((
            read_u64_be(payload, 4)?,
            read_u64_be(payload, 12)?,
            read_u32_be(payload, 20)?,
        ))
    } else if version == 0 {
        Some((
            u64::from(read_u32_be(payload, 4)?),
            u64::from(read_u32_be(payload, 8)?),
            read_u32_be(payload, 12)?,
        ))
    } else {
        None
    }
}

fn parse_mvhd_timescale(payload: &[u8]) -> Option<u32> {
    parse_mvhd(payload).map(|(_, _, ts)| ts)
}

fn parse_elst(payload: &[u8]) -> Option<Vec<EditListEntry>> {
    let version = *payload.first()?;
    let count = read_u32_be(payload, 4)? as usize;
    let mut out = Vec::with_capacity(count.min(1024));
    if version == 1 {
        for i in 0..count {
            let base = 8 + i * 20;
            out.push(EditListEntry {
                segment_duration: read_u64_be(payload, base)?,
                media_time: read_i64_be(payload, base + 8)?,
                media_rate_integer: read_i16_be(payload, base + 16)?,
                media_rate_fraction: read_i16_be(payload, base + 18)?,
            });
        }
    } else if version == 0 {
        for i in 0..count {
            let base = 8 + i * 12;
            out.push(EditListEntry {
                segment_duration: u64::from(read_u32_be(payload, base)?),
                media_time: i64::from(read_i32_be(payload, base + 4)?),
                media_rate_integer: read_i16_be(payload, base + 8)?,
                media_rate_fraction: read_i16_be(payload, base + 10)?,
            });
        }
    } else {
        return None;
    }
    Some(out)
}

fn read_moov_bytes(file: &mut File) -> Result<Option<Vec<u8>>, EncodeError> {
    let file_len = file.metadata()?.len();
    let mut pos = 0u64;
    let mut header = [0u8; 16];
    while file_len - pos >= 8 {
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut header[..8])?;
        let size32 = u32::from_be_bytes(header[0..4].try_into().unwrap()) as u64;
        let kind: [u8; 4] = header[4..8].try_into().unwrap();
        let (hdr_len, atom_size) = if size32 == 1 {
            if file_len - pos < 16 {
                break;
            }
            file.read_exact(&mut header[8..16])?;
            (16u64, u64::from_be_bytes(header[8..16].try_into().unwrap()))
        } else if size32 == 0 {
            (8u64, file_len - pos)
        } else {
            (8u64, size32)
        };
        if atom_size < hdr_len || atom_size > file_len - pos {
            break;
        }
        if &kind == b"moov" {
            const MAX_MOOV_BYTES: usize = 128 << 20;
            let payload_len = usize::try_from(atom_size - hdr_len)
                .map_err(|_| EncodeError::ContainerSize)?;
            if payload_len > MAX_MOOV_BYTES {
                return Err(EncodeError::ContainerSize);
            }
            let mut buf = Vec::new();
            buf.try_reserve_exact(payload_len)
                .map_err(|_| EncodeError::ContainerSize)?;
            buf.resize(payload_len, 0u8);
            file.read_exact(&mut buf)?;
            return Ok(Some(buf));
        }
        pos += atom_size;
    }
    Ok(None)
}

fn stts_is_variable_frame_rate(stts: &[(u32, u32)]) -> bool {
    let non_zero: Vec<(u32, u32)> = stts.iter().copied().filter(|&(c, _)| c > 0).collect();
    if non_zero.is_empty() {
        return true;
    }
    if non_zero.len() == 1 {
        return false;
    }
    let primary_delta = non_zero[0].1;
    // Allow only a single trailing rounding frame whose delta is within 1% of nominal;
    // any other multi-delta table indicates variable frame rate.
    for (idx, &(count, delta)) in non_zero.iter().enumerate().skip(1) {
        if delta == primary_delta {
            continue;
        }
        let is_last_single_frame = idx + 1 == non_zero.len() && count == 1;
        let diff = delta.abs_diff(primary_delta);
        if !is_last_single_frame || u64::from(diff) * 100 > u64::from(primary_delta.max(1)) {
            return true;
        }
    }
    false
}

/// Fast `moov`-only inspection of video VFR, track edit lists, and timed metadata tracks.
pub fn inspect_source_timing(path: &Path) -> Result<SourceTiming, EncodeError> {
    let mut file = File::open(path)?;
    let Some(moov) = read_moov_bytes(&mut file)? else {
        return Ok(SourceTiming::default());
    };
    let mut timing = SourceTiming::default();
    let movie_timescale = find_atom(&moov, 0, moov.len(), b"mvhd")
        .and_then(|mvhd| parse_mvhd_timescale(&moov[mvhd.payload_start..mvhd.end]))
        .unwrap_or(0);
    for atom in parse_atoms(&moov, 0, moov.len()) {
        if &atom.kind != b"trak" {
            continue;
        }
        let Some(mdia) = find_atom(&moov, atom.payload_start, atom.end, b"mdia") else {
            continue;
        };
        let Some(hdlr) = find_atom(&moov, mdia.payload_start, mdia.end, b"hdlr") else {
            continue;
        };
        let Some(handler) = parse_hdlr_type(&moov[hdlr.payload_start..hdlr.end]) else {
            continue;
        };
        let track_elst = find_atom(&moov, atom.payload_start, atom.end, b"edts")
            .and_then(|edts| find_atom(&moov, edts.payload_start, edts.end, b"elst"))
            .and_then(|elst| parse_elst(&moov[elst.payload_start..elst.end]));

        if &handler == b"vide" {
            let stbl = find_atom(&moov, mdia.payload_start, mdia.end, b"minf")
                .and_then(|minf| find_atom(&moov, minf.payload_start, minf.end, b"stbl"));
            let sample_count = stbl
                .and_then(|stbl| find_atom(&moov, stbl.payload_start, stbl.end, b"stsz"))
                .and_then(|stsz| read_u32_be(&moov[stsz.payload_start..stsz.end], 8))
                .unwrap_or(0);
            let entry_fourcc = stbl
                .and_then(|stbl| find_atom(&moov, stbl.payload_start, stbl.end, b"stsd"))
                .and_then(|stsd| moov[stsd.payload_start..stsd.end].get(12..16));
            let is_cover_art = sample_count <= 1
                && matches!(entry_fourcc, Some(b"png " | b"jpeg" | b"mjpg"));
            if !is_cover_art {
                timing.video_tracks += 1;
            }
            // Check for non-square `pasp` inside the video sample entry.
            if let Some(stsd) =
                stbl.and_then(|stbl| find_atom(&moov, stbl.payload_start, stbl.end, b"stsd"))
            {
                let entry_start = stsd.payload_start + 8;
                if entry_start + 86 <= stsd.end {
                    for sub in parse_atoms(&moov, entry_start + 86, stsd.end) {
                        if &sub.kind == b"pasp" && sub.end - sub.payload_start >= 8 {
                            let h = read_u32_be(&moov[sub.payload_start..sub.end], 0).unwrap_or(1);
                            let v = read_u32_be(&moov[sub.payload_start..sub.end], 4).unwrap_or(1);
                            if h > 0 && v > 0 && h != v {
                                timing.has_non_square_pasp = true;
                            }
                        }
                    }
                }
            }
            if let Some(stts) = stbl
                .and_then(|stbl| find_atom(&moov, stbl.payload_start, stbl.end, b"stts"))
                .and_then(|stts| parse_stts(&moov[stts.payload_start..stts.end]))
            {
                if stts_is_variable_frame_rate(&stts) {
                    timing.video_vfr = true;
                }
            } else {
                timing.video_vfr = true;
            }
            if let Some(entries) = track_elst {
                let unsupported = entries.len() > 1
                    || entries.iter().any(|e| {
                        e.media_time < 0
                            || e.media_rate_integer != 1
                            || e.media_rate_fraction != 0
                    });
                if unsupported {
                    timing.video_has_edit_list = true;
                }
            }
        } else if &handler == b"soun" {
            let stsd = find_atom(&moov, mdia.payload_start, mdia.end, b"minf")
                .and_then(|minf| find_atom(&moov, minf.payload_start, minf.end, b"stbl"))
                .and_then(|stbl| find_atom(&moov, stbl.payload_start, stbl.end, b"stsd"));
            if let Some(stsd) = stsd {
                let stsd_data = &moov[stsd.payload_start..stsd.end];
                if let Some(fourcc) = stsd_data.get(12..16) {
                    if fourcc != b"mp4a" {
                        timing.has_non_aac_audio = true;
                    }
                }
                let ch = if stsd_data
                    .get(24..26)
                    .is_some_and(|v| u16::from_be_bytes([v[0], v[1]]) == 2)
                {
                    stsd_data
                        .get(48..52)
                        .and_then(|b| u16::try_from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok())
                        .unwrap_or(0)
                } else {
                    stsd_data
                        .get(32..34)
                        .map(|b| u16::from_be_bytes([b[0], b[1]]))
                        .unwrap_or(0)
                };
                if ch > 0 {
                    timing.max_audio_channels = timing.max_audio_channels.max(ch);
                }
            }
            if let Some(entries) = track_elst {
                if !entries.is_empty()
                    && (movie_timescale == 0
                        || entries
                            .iter()
                            .any(|e| e.media_rate_integer != 1 || e.media_rate_fraction != 0))
                {
                    timing.audio_has_unsupported_edit_list = true;
                }
            }
        } else if &handler == b"meta" {
            timing.has_timed_metadata = true;
        } else if &handler == b"tmcd" {
            timing.has_timecode_tracks = true;
        } else if matches!(&handler, b"sbtl" | b"text" | b"clcp" | b"subt" | b"subp") {
            timing.has_subtitle_tracks = true;
        }
    }
    Ok(timing)
}

#[derive(Clone, Copy, Debug)]
struct TkhdInfo {
    creation_time: u64,
    modification_time: u64,
    flags: u32,
    layer: u16,
    alternate_group: u16,
    volume: u16,
    rotation: Rotation,
}

fn parse_tkhd_info(payload: &[u8]) -> Option<TkhdInfo> {
    let version = *payload.first()?;
    let flags = u32::from_be_bytes([0, *payload.get(1)?, *payload.get(2)?, *payload.get(3)?]);
    let (creation_time, modification_time, layer_off, alt_off, vol_off, mat_off) = if version == 1 {
        (
            read_u64_be(payload, 4)?,
            read_u64_be(payload, 12)?,
            44,
            46,
            48,
            52,
        )
    } else if version == 0 {
        (
            u64::from(read_u32_be(payload, 4)?),
            u64::from(read_u32_be(payload, 8)?),
            32,
            34,
            36,
            40,
        )
    } else {
        return None;
    };
    let layer = read_u16_be(payload, layer_off)?;
    let alternate_group = read_u16_be(payload, alt_off)?;
    let volume = read_u16_be(payload, vol_off)?;
    let mut matrix = [0u32; 9];
    for (i, slot) in matrix.iter_mut().enumerate() {
        *slot = read_u32_be(payload, mat_off + i * 4)?;
    }
    Some(TkhdInfo {
        creation_time,
        modification_time,
        flags,
        layer,
        alternate_group,
        volume,
        rotation: Rotation::from_tkhd_matrix(matrix),
    })
}

fn parse_mdhd(payload: &[u8]) -> Option<(u64, u64, u32, u64, u16)> {
    let version = *payload.first()?;
    if version == 1 {
        let creation_time = read_u64_be(payload, 4)?;
        let modification_time = read_u64_be(payload, 12)?;
        let timescale = read_u32_be(payload, 20)?;
        let duration = read_u64_be(payload, 24)?;
        let language = read_u16_be(payload, 32)?;
        Some((creation_time, modification_time, timescale, duration, language))
    } else if version == 0 {
        let creation_time = u64::from(read_u32_be(payload, 4)?);
        let modification_time = u64::from(read_u32_be(payload, 8)?);
        let timescale = read_u32_be(payload, 12)?;
        let duration = u64::from(read_u32_be(payload, 16)?);
        let language = read_u16_be(payload, 20)?;
        Some((creation_time, modification_time, timescale, duration, language))
    } else {
        None
    }
}

fn parse_hdlr_type(payload: &[u8]) -> Option<[u8; 4]> {
    payload.get(8..12)?.try_into().ok()
}

fn parse_stts(payload: &[u8]) -> Option<Vec<(u32, u32)>> {
    let count = read_u32_be(payload, 4)? as usize;
    let mut out = Vec::with_capacity(count.min(65_536));
    for i in 0..count {
        let base = 8 + i * 8;
        out.push((read_u32_be(payload, base)?, read_u32_be(payload, base + 4)?));
    }
    Some(out)
}

fn parse_stsc(payload: &[u8]) -> Option<Vec<(u32, u32, u32)>> {
    let count = read_u32_be(payload, 4)? as usize;
    let mut out = Vec::with_capacity(count.min(65_536));
    for i in 0..count {
        let base = 8 + i * 12;
        out.push((
            read_u32_be(payload, base)?,
            read_u32_be(payload, base + 4)?,
            read_u32_be(payload, base + 8)?,
        ));
    }
    Some(out)
}

fn parse_sample_sizes(kind: [u8; 4], payload: &[u8], file_len: u64) -> Option<Vec<u32>> {
    const MAX_UNIFORM_SAMPLES: usize = 16_000_000;
    let field = read_u32_be(payload, 4)?;
    let count = read_u32_be(payload, 8)? as usize;
    let data = payload.get(12..)?;
    match (&kind, field) {
        (b"stsz", 0) if data.len() == count.checked_mul(4)? => Some(
            data.chunks_exact(4)
                .map(|size| u32::from_be_bytes(size.try_into().unwrap()))
                .collect(),
        ),
        (b"stsz", _)
            if field != 0
                && count <= MAX_UNIFORM_SAMPLES
                && data.is_empty()
                && u64::from(field).checked_mul(count as u64).is_some_and(|n| n <= file_len) =>
        {
            let mut out = Vec::new();
            out.try_reserve_exact(count).ok()?;
            out.resize(count, field);
            Some(out)
        }
        (b"stz2", 4) if data.len() == count.div_ceil(2) => Some(
            data.iter()
                .flat_map(|&packed| [u32::from(packed >> 4), u32::from(packed & 15)])
                .take(count)
                .collect(),
        ),
        (b"stz2", 8) if data.len() == count => Some(data.iter().copied().map(u32::from).collect()),
        (b"stz2", 16) if data.len() == count.checked_mul(2)? => Some(
            data.chunks_exact(2)
                .map(|size| u32::from(u16::from_be_bytes(size.try_into().unwrap())))
                .collect(),
        ),
        _ => None,
    }
}

fn parse_chunk_offsets(stbl: &[u8], stbl_start: usize, stbl_end: usize) -> Option<Vec<u64>> {
    if let Some(stco) = find_atom(stbl, stbl_start, stbl_end, b"stco") {
        let payload = &stbl[stco.payload_start..stco.end];
        let count = read_u32_be(payload, 4)? as usize;
        let mut out = Vec::with_capacity(count.min(65_536));
        for i in 0..count {
            out.push(u64::from(read_u32_be(payload, 8 + i * 4)?));
        }
        return Some(out);
    }
    if let Some(co64) = find_atom(stbl, stbl_start, stbl_end, b"co64") {
        let payload = &stbl[co64.payload_start..co64.end];
        let count = read_u32_be(payload, 4)? as usize;
        let mut out = Vec::with_capacity(count.min(65_536));
        for i in 0..count {
            out.push(read_u64_be(payload, 8 + i * 8)?);
        }
        return Some(out);
    }
    None
}

fn invalid_audio_table() -> EncodeError {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "cannot remux an incomplete or unsupported MP4 audio track",
    )
    .into()
}

fn read_audio_samples(
    file: &mut File,
    sample_sizes: &[u32],
    stsc: &[(u32, u32, u32)],
    chunk_offsets: &[u64],
    description_count: u32,
) -> Result<(Vec<u8>, Vec<(u32, u32)>), EncodeError> {
    if sample_sizes.is_empty()
        || stsc.first().is_none_or(|entry| entry.0 != 1)
        || stsc
            .last()
            .is_some_and(|entry| entry.0 as usize > chunk_offsets.len())
        || stsc.windows(2).any(|entries| entries[0].0 >= entries[1].0)
        || stsc
            .iter()
            .any(|&(_, count, index)| count == 0 || !(1..=description_count).contains(&index))
    {
        return Err(invalid_audio_table());
    }
    let total_bytes: usize = sample_sizes
        .iter()
        .try_fold(0usize, |acc, &sz| acc.checked_add(sz as usize))
        .ok_or(EncodeError::ContainerSize)?;
    if total_bytes as u64 > file.metadata()?.len() {
        return Err(invalid_audio_table());
    }
    let mut samples_data = vec![0u8; total_bytes];
    let mut description_runs: Vec<(u32, u32)> = Vec::new();
    let mut sample_idx = 0usize;
    let mut write_pos = 0usize;
    for (entry_idx, &(first_chunk, samples_per_chunk, description)) in stsc.iter().enumerate() {
        let start_chunk = (first_chunk - 1) as usize;
        let end_chunk = stsc.get(entry_idx + 1).map_or(
            chunk_offsets.len(),
            |&(next_first, _, _)| (next_first - 1) as usize,
        );
        let run_count = (end_chunk - start_chunk)
            .checked_mul(samples_per_chunk as usize)
            .filter(|&count| count <= sample_sizes.len() - sample_idx)
            .ok_or_else(invalid_audio_table)? as u32;
        if let Some((count, _)) = description_runs.last_mut().filter(|run| run.1 == description) {
            *count += run_count;
        } else {
            description_runs.push((run_count, description));
        }
        for &offset in &chunk_offsets[start_chunk..end_chunk] {
            let count = samples_per_chunk as usize;
            let chunk_bytes: usize = sample_sizes[sample_idx..sample_idx + count]
                .iter()
                .map(|&s| s as usize)
                .sum();
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut samples_data[write_pos..write_pos + chunk_bytes])?;
            write_pos += chunk_bytes;
            sample_idx += count;
        }
    }
    if sample_idx != sample_sizes.len() {
        return Err(invalid_audio_table());
    }
    Ok((samples_data, description_runs))
}

/// Extract display rotation, all `soun` audio tracks, and top-level `moov/udta`
/// metadata boxes from an ISO-BMFF (`.mp4` or `.mov`) file.
pub fn extract_source_media(path: &Path) -> Result<ContainerMetadata, EncodeError> {
    let mut file = File::open(path)?;
    let Some(moov) = read_moov_bytes(&mut file)? else {
        return Ok(ContainerMetadata::default());
    };
    let (movie_creation, movie_modification, movie_timescale) =
        find_atom(&moov, 0, moov.len(), b"mvhd")
            .and_then(|mvhd| parse_mvhd(&moov[mvhd.payload_start..mvhd.end]))
            .unwrap_or((0, 0, 0));
    let mut meta = ContainerMetadata {
        creation_time: movie_creation,
        modification_time: movie_modification,
        ..ContainerMetadata::default()
    };
    let mut saw_video = false;
    for atom in parse_atoms(&moov, 0, moov.len()) {
        if &atom.kind == b"udta" || &atom.kind == b"meta" {
            meta.udta_boxes.push(moov[atom.start..atom.end].to_vec());
            continue;
        }
        if &atom.kind != b"trak" {
            continue;
        }
        let Some(mdia) = find_atom(&moov, atom.payload_start, atom.end, b"mdia") else {
            continue;
        };
        let Some(hdlr) = find_atom(&moov, mdia.payload_start, mdia.end, b"hdlr") else {
            continue;
        };
        let Some(handler) = parse_hdlr_type(&moov[hdlr.payload_start..hdlr.end]) else {
            continue;
        };
        let tkhd_info = find_atom(&moov, atom.payload_start, atom.end, b"tkhd")
            .and_then(|tkhd| parse_tkhd_info(&moov[tkhd.payload_start..tkhd.end]));

        if &handler == b"vide" && !saw_video {
            saw_video = true;
            if let Some(info) = tkhd_info {
                meta.rotation = info.rotation;
                meta.video_creation_time = info.creation_time;
                meta.video_modification_time = info.modification_time;
            }
            if let Some((c, m, _, _, _)) = find_atom(&moov, mdia.payload_start, mdia.end, b"mdhd")
                .and_then(|mdhd| parse_mdhd(&moov[mdhd.payload_start..mdhd.end]))
            {
                meta.video_media_creation_time = c;
                meta.video_media_modification_time = m;
            }
        } else if &handler == b"soun" {
            let payload = |box_: Atom| &moov[box_.payload_start..box_.end];
            let (mdhd_creation_time, mdhd_modification_time, timescale, duration, language) =
                find_atom(&moov, mdia.payload_start, mdia.end, b"mdhd")
                    .and_then(|mdhd| parse_mdhd(payload(mdhd)))
                    .ok_or_else(invalid_audio_table)?;
            let stbl = find_atom(&moov, mdia.payload_start, mdia.end, b"minf")
                .and_then(|minf| find_atom(&moov, minf.payload_start, minf.end, b"stbl"))
                .ok_or_else(invalid_audio_table)?;
            let table = |kind| find_atom(&moov, stbl.payload_start, stbl.end, kind);
            let stsd_payload = table(b"stsd").map(payload).ok_or_else(invalid_audio_table)?;
            let description_count = read_u32_be(stsd_payload, 4).ok_or_else(invalid_audio_table)?;
            let descriptions = parse_atoms(stsd_payload, 8, stsd_payload.len());
            if descriptions.len() != description_count as usize
                || descriptions.last().map(|entry| entry.end) != Some(stsd_payload.len())
            {
                return Err(invalid_audio_table());
            }
            let stts = table(b"stts")
                .and_then(|atom| parse_stts(payload(atom)))
                .ok_or_else(invalid_audio_table)?;
            let stsc = table(b"stsc")
                .and_then(|atom| parse_stsc(payload(atom)))
                .ok_or_else(invalid_audio_table)?;
            let size_table = table(b"stsz")
                .or_else(|| table(b"stz2"))
                .ok_or_else(invalid_audio_table)?;
            let sample_sizes = parse_sample_sizes(
                size_table.kind,
                payload(size_table),
                file.metadata()?.len(),
            )
            .ok_or_else(invalid_audio_table)?;
            let chunk_offsets = parse_chunk_offsets(&moov, stbl.payload_start, stbl.end)
                .ok_or_else(invalid_audio_table)?;
            let timed_samples = stts.iter().map(|&(count, _)| u64::from(count)).sum::<u64>();
            if timed_samples != sample_sizes.len() as u64 {
                return Err(invalid_audio_table());
            }
            let edit_list = find_atom(&moov, atom.payload_start, atom.end, b"edts")
                .and_then(|edts| find_atom(&moov, edts.payload_start, edts.end, b"elst"))
                .and_then(|elst| parse_elst(&moov[elst.payload_start..elst.end]))
                .unwrap_or_default();
            let ctts_payload = find_atom(&moov, stbl.payload_start, stbl.end, b"ctts")
                .map(|ctts| moov[ctts.payload_start..ctts.end].to_vec());
            let elng_box = find_atom(&moov, mdia.payload_start, mdia.end, b"elng")
                .map(|elng| moov[elng.start..elng.end].to_vec());
            let (samples_data, sample_description_runs) = read_audio_samples(
                &mut file,
                &sample_sizes,
                &stsc,
                &chunk_offsets,
                description_count,
            )?;
            let (
                tkhd_creation_time,
                tkhd_modification_time,
                tkhd_flags,
                layer,
                alternate_group,
                volume,
            ) = match tkhd_info {
                Some(info) => (
                    info.creation_time,
                    info.modification_time,
                    info.flags,
                    info.layer,
                    info.alternate_group,
                    info.volume,
                ),
                None => (0, 0, 7, 0, 0, 0x0100),
            };
            meta.audio_tracks.push(AudioTrack {
                timescale,
                duration,
                language,
                tkhd_creation_time,
                tkhd_modification_time,
                mdhd_creation_time,
                mdhd_modification_time,
                tkhd_flags,
                layer,
                alternate_group,
                volume,
                elng_box,
                source_movie_timescale: movie_timescale,
                edit_list,
                stsd_payload: stsd_payload.to_vec(),
                stts,
                ctts_payload,
                sample_sizes,
                sample_description_runs,
                samples_data,
            });
        }
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{media::mp4, ColorRange, Transfer, VideoSettings};

    #[test]
    fn compact_sample_sizes_support_all_field_widths() {
        for (field, bytes, expected) in [
            (4, &[0x35, 0x70][..], [3, 5, 7]),
            (8, &[19, 122, 255][..], [19, 122, 255]),
            (16, &[0, 40, 1, 0, 16, 0][..], [40, 256, 4096]),
        ] {
            let mut payload = vec![0, 0, 0, 0, 0, 0, 0, field, 0, 0, 0, 3];
            payload.extend_from_slice(bytes);
            assert_eq!(parse_sample_sizes(*b"stz2", &payload, 10000).unwrap(), expected);
        }
    }

    #[test]
    fn bilingual_audio_preserves_track_settings_and_sample_description_switches() {
        let settings = VideoSettings {
            width: 16,
            height: 16,
            frame_rate_num: 24,
            frame_rate_den: 1,
            transfer: Transfer::Bt709,
            qp: 28,
            rotation: Rotation::Deg0,
            color_space: Some(crate::ColorSpace::Bt709),
            color_range: ColorRange::Limited,
        };
        let mut stsd = vec![0u8; 8];
        stsd[7] = 1; // entry_count = 1
        stsd.extend_from_slice(&[0, 0, 0, 12, b'm', b'p', b'4', b'a', 0, 0, 0, 0]);
        let mut multiple_stsd = stsd.clone();
        multiple_stsd[7] = 2;
        multiple_stsd.extend_from_slice(&[0, 0, 0, 12, b'm', b'p', b'4', b'a', 0, 0, 0, 1]);
        let extras = ContainerMetadata {
            rotation: Rotation::Deg0,
            creation_time: 3_703_129_689,
            modification_time: 3_703_129_690,
            video_creation_time: 3_703_129_689,
            video_modification_time: 3_703_129_690,
            video_media_creation_time: 3_703_129_689,
            video_media_modification_time: 3_703_129_690,
            audio_tracks: vec![
                AudioTrack {
                    timescale: 48_000,
                    duration: 3072,
                    language: 0x15c7, // eng
                    tkhd_creation_time: 3_703_129_689,
                    tkhd_modification_time: 3_703_129_690,
                    mdhd_creation_time: 3_703_129_689,
                    mdhd_modification_time: 3_703_129_690,
                    tkhd_flags: 0x3,  // enabled + in_movie
                    layer: 0,
                    alternate_group: 1,
                    volume: 0x0100,
                    elng_box: None,
                    source_movie_timescale: 1000,
                    edit_list: Vec::new(),
                    stsd_payload: multiple_stsd,
                    stts: vec![(3, 1024)],
                    ctts_payload: None,
                    sample_sizes: vec![3, 2, 4],
                    sample_description_runs: vec![(1, 2), (1, 1), (1, 2)],
                    samples_data: vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
                },
                AudioTrack {
                    timescale: 48_000,
                    duration: 2048,
                    language: 0x690f, // zho
                    tkhd_creation_time: 3_703_129_689,
                    tkhd_modification_time: 3_703_129_690,
                    mdhd_creation_time: 3_703_129_689,
                    mdhd_modification_time: 3_703_129_690,
                    tkhd_flags: 0x2,  // disabled, in_movie only
                    layer: 2,
                    alternate_group: 1,
                    volume: 0x0000, // explicitly muted (0 volume must not become 0x0100)
                    elng_box: None,
                    source_movie_timescale: 1000,
                    edit_list: Vec::new(),
                    stsd_payload: stsd,
                    stts: vec![(2, 1024)],
                    ctts_payload: None,
                    sample_sizes: vec![4, 4],
                    sample_description_runs: vec![(2, 1)],
                    samples_data: vec![9, 10, 11, 12, 13, 14, 15, 16],
                },
            ],
            udta_boxes: Vec::new(),
        };
        let video_sample = vec![0u8; 16];
        let video_offset = (mp4::FILE_TYPE.len() + 8) as u64;
        let audio0_offset = video_offset + video_sample.len() as u64;
        let audio1_offset = audio0_offset + extras.audio_tracks[0].samples_data.len() as u64;
        let moov = mp4::movie_with_extras(
            settings,
            &[1, 0, 0, 0],
            &[video_sample.len() as u32],
            &[1],
            &[],
            video_offset,
            &[audio0_offset, audio1_offset],
            &extras,
        )
        .unwrap();
        let mut mp4_bytes = Vec::new();
        mp4_bytes.extend_from_slice(mp4::FILE_TYPE);
        let mdat_len = 8 + video_sample.len()
            + extras.audio_tracks.iter().map(|track| track.samples_data.len()).sum::<usize>();
        mp4_bytes.extend_from_slice(&(mdat_len as u32).to_be_bytes());
        mp4_bytes.extend_from_slice(b"mdat");
        mp4_bytes.extend_from_slice(&video_sample);
        mp4_bytes.extend_from_slice(&extras.audio_tracks[0].samples_data);
        mp4_bytes.extend_from_slice(&extras.audio_tracks[1].samples_data);
        mp4_bytes.extend_from_slice(&moov);

        let mut faststart = Vec::new();
        mp4::write_faststart(std::io::Cursor::new(&mp4_bytes), &mut faststart).unwrap();
        assert_eq!(&faststart[mp4::FILE_TYPE.len() + 4..mp4::FILE_TYPE.len() + 8], b"moov");

        let tmp = std::env::temp_dir().join(format!(
            "tinymedia-hevc-bilingual-test-{}.mp4",
            std::process::id()
        ));
        std::fs::write(&tmp, &faststart).unwrap();
        let extracted = extract_source_media(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(extracted.audio_tracks.len(), 2);
        assert_eq!(extracted.audio_tracks[0].samples_data, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(extracted.audio_tracks[0].stsd_payload, extras.audio_tracks[0].stsd_payload);
        assert_eq!(extracted.audio_tracks[0].sample_description_runs, vec![(1, 2), (1, 1), (1, 2)]);
        assert_eq!(extracted.audio_tracks[0].sample_sizes, vec![3, 2, 4]);
        assert_eq!(extracted.audio_tracks[1].samples_data, vec![9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(extracted.audio_tracks[0].language, 0x15c7);
        assert_eq!(extracted.audio_tracks[0].tkhd_flags, 0x3);
        assert_eq!(extracted.audio_tracks[0].alternate_group, 1);
        assert_eq!(extracted.audio_tracks[0].volume, 0x0100);
        assert_eq!(extracted.audio_tracks[1].language, 0x690f);
        assert_eq!(extracted.audio_tracks[1].tkhd_flags, 0x2);
        assert_eq!(extracted.audio_tracks[1].layer, 2);
        assert_eq!(extracted.audio_tracks[1].alternate_group, 1);
        assert_eq!(extracted.creation_time, 3_703_129_689);
        assert_eq!(extracted.video_creation_time, 3_703_129_689);
        assert_eq!(extracted.video_media_creation_time, 3_703_129_689);
        assert_eq!(extracted.audio_tracks[0].tkhd_creation_time, 3_703_129_689);
        assert_eq!(extracted.audio_tracks[0].mdhd_creation_time, 3_703_129_689);
        assert_eq!(extracted.audio_tracks[1].volume, 0x0000);
    }
}
