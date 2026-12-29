//! Sample tables and ISO-BMFF container writer for HEVC video with optional
//! display rotation, CICP colour metadata, passthrough audio tracks, and `udta`.

use crate::{EncodeError, Rotation, VideoSettings};

pub(crate) const FILE_TYPE: &[u8] = b"\0\0\0\x1cftypisom\0\0\x02\0isomiso6mp41";
const IDENTITY_MATRIX: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000];

/// A single entry in an ISO-BMFF `elst` (Edit List) box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditListEntry {
    /// Duration of this edit segment in the source movie (`mvhd`) timescale.
    pub segment_duration: u64,
    /// Starting time within the track's media (`mdhd`) timescale, or `-1` for an empty edit (delay).
    pub media_time: i64,
    pub media_rate_integer: i16,
    pub media_rate_fraction: i16,
}

/// A parsed audio track ready to be muxed bit-exact alongside the HEVC video track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTrack {
    pub timescale: u32,
    pub duration: u64,
    pub language: u16,
    /// Original `tkhd` creation/modification timestamps (seconds since 1904).
    pub tkhd_creation_time: u64,
    pub tkhd_modification_time: u64,
    /// Original `mdhd` creation/modification timestamps (seconds since 1904).
    pub mdhd_creation_time: u64,
    pub mdhd_modification_time: u64,
    /// Original 24-bit `tkhd` flags (bit 0 = track_enabled, bit 1 = in_movie, bit 2 = in_preview).
    pub tkhd_flags: u32,
    pub layer: u16,
    pub alternate_group: u16,
    pub volume: u16,
    /// Optional raw `elng` box (including 8-byte header) from source `mdia` for BCP-47 language tags.
    pub elng_box: Option<Vec<u8>>,
    /// Source movie (`mvhd`) timescale used to interpret `edit_list` segment durations.
    pub source_movie_timescale: u32,
    /// Optional `edts/elst` entries preserving start delays and AAC priming offsets.
    pub edit_list: Vec<EditListEntry>,
    /// Raw contents of the `stsd` fullbox (version/flags + entry_count + sample entries).
    pub stsd_payload: Vec<u8>,
    /// `(sample_count, sample_delta)` pairs from `stts`.
    pub stts: Vec<(u32, u32)>,
    /// Optional raw `ctts` fullbox payload if present in the source.
    pub ctts_payload: Option<Vec<u8>>,
    /// Per-sample byte lengths from `stsz` or `stz2`.
    pub sample_sizes: Vec<u32>,
    /// Consecutive `(sample_count, stsd_index)` runs, with one-based description indices.
    /// Each run can be muxed as one chunk without changing the decoding configuration.
    pub sample_description_runs: Vec<(u32, u32)>,
    /// Contiguous raw audio sample bytes in decoding order.
    pub samples_data: Vec<u8>,
}

/// Optional container-level metadata and auxiliary tracks carried into the output MP4.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContainerMetadata {
    pub rotation: Rotation,
    /// Movie header (`mvhd`) timestamps in seconds since 1904 (0 when unset).
    pub creation_time: u64,
    pub modification_time: u64,
    /// Primary video track `tkhd` timestamps in seconds since 1904.
    pub video_creation_time: u64,
    pub video_modification_time: u64,
    /// Primary video track `mdhd` timestamps in seconds since 1904.
    pub video_media_creation_time: u64,
    pub video_media_modification_time: u64,
    pub audio_tracks: Vec<AudioTrack>,
    /// Complete raw `udta` box bytes (including 8-byte box header) copied into `moov`.
    pub udta_boxes: Vec<Vec<u8>>,
}

impl ContainerMetadata {
    pub fn has_timestamps(&self) -> bool {
        self.creation_time != 0
            || self.modification_time != 0
            || self.video_creation_time != 0
            || self.video_modification_time != 0
            || self.video_media_creation_time != 0
            || self.video_media_modification_time != 0
            || self.audio_tracks.iter().any(|a| {
                a.tkhd_creation_time != 0
                    || a.tkhd_modification_time != 0
                    || a.mdhd_creation_time != 0
                    || a.mdhd_modification_time != 0
            })
    }

    pub fn clear_timestamps(&mut self) {
        self.creation_time = 0;
        self.modification_time = 0;
        self.video_creation_time = 0;
        self.video_modification_time = 0;
        self.video_media_creation_time = 0;
        self.video_media_modification_time = 0;
        for audio in &mut self.audio_tracks {
            audio.tkhd_creation_time = 0;
            audio.tkhd_modification_time = 0;
            audio.mdhd_creation_time = 0;
            audio.mdhd_modification_time = 0;
        }
    }

    /// Losslessly strip ISO/IEC 14496-3 `ID_FIL` (`EXT_FILL_DATA`, `0xA5` padding)
    /// trailing chains from AAC-LC packets. Preserves exact PCM output, sample counts,
    /// timestamps, edit lists, and track count.
    pub fn strip_aac_fill_padding(&mut self) {
        for audio in &mut self.audio_tracks {
            audio.strip_aac_fill_padding();
        }
    }
}

impl AudioTrack {
    /// Returns `true` if the track's `stsd` sample entry fourcc is `mp4a` (AAC/MPEG-4 audio).
    pub fn is_aac(&self) -> bool {
        self.stsd_payload.get(12..16) == Some(b"mp4a")
    }

    /// Returns the track's channel count (from AAC-LC `AudioSpecificConfig` when present,
    /// falling back to QuickTime Sound Sample Description v2 or ISO-BMFF `AudioSampleEntry`).
    pub fn channel_count(&self) -> Option<u16> {
        if let Some((channels, _)) = aac_lc_stsd_info(&self.stsd_payload) {
            return Some(u16::from(channels));
        }
        if self.stsd_payload.len() >= 52
            && u16::from_be_bytes(self.stsd_payload[24..26].try_into().ok()?) == 2
        {
            let ch = u32::from_be_bytes(self.stsd_payload[48..52].try_into().ok()?);
            if let Ok(ch16) = u16::try_from(ch) {
                if ch16 > 0 {
                    return Some(ch16);
                }
            }
        }
        if self.stsd_payload.len() < 34 {
            return None;
        }
        let ch = u16::from_be_bytes(self.stsd_payload[32..34].try_into().ok()?);
        (ch > 0).then_some(ch)
    }

    /// Losslessly strips redundant `EXT_FILL_DATA` (`0xA5`) padding from plain
    /// AAC-LC mono/stereo silent frames (ISO/IEC 14496-3) while preserving bit-exact PCM.
    pub fn strip_aac_fill_padding(&mut self) {
        let Some((channels, max_sfb_limit)) = aac_lc_stsd_info(&self.stsd_payload) else {
            return;
        };
        // Validate all packet boundaries before changing the buffer. Moving
        // toward the front cannot overwrite any packet that is still unread.
        let total = self.sample_sizes.iter().try_fold(0usize, |n, &size| {
            n.checked_add(size as usize)
        });
        if total != Some(self.samples_data.len()) {
            return;
        }
        let mut src = 0;
        let mut dst = 0;
        for size in &mut self.sample_sizes {
            let end = src + *size as usize;
            if let Some(trimmed) =
                strip_aac_ext_fill_data(&self.samples_data[src..end], channels, max_sfb_limit)
            {
                self.samples_data[dst..dst + trimmed.len()].copy_from_slice(&trimmed);
                *size = trimmed.len() as u32;
            } else if dst != src {
                self.samples_data.copy_within(src..end, dst);
            }
            dst += *size as usize;
            src = end;
        }
        self.samples_data.truncate(dst);
    }
}

/// ISO/IEC 14496-3 Table 4.110 `max_sfb` limits for long windows by `samplingFrequencyIndex` (0..=11).
const AAC_LONG_MAX_SFB: [usize; 12] = [41, 41, 47, 49, 49, 51, 47, 47, 43, 43, 43, 40];

fn aac_lc_stsd_info(stsd_payload: &[u8]) -> Option<(u8, usize)> {
    if stsd_payload.len() < 44 {
        return None;
    }
    let entry_count = u32::from_be_bytes(stsd_payload[4..8].try_into().unwrap());
    if entry_count != 1 {
        return None;
    }
    let entry_size = u32::from_be_bytes(stsd_payload[8..12].try_into().unwrap()) as usize;
    if &stsd_payload[12..16] != b"mp4a" || entry_size < 36 || 8 + entry_size > stsd_payload.len() {
        return None;
    }
    let body = &stsd_payload[16..8 + entry_size];
    let version = u16::from_be_bytes(body[8..10].try_into().unwrap());
    let mut pos = match version {
        0 => 28,
        1 => 44,
        2 => 64,
        _ => return None,
    };
    while pos + 8 <= body.len() {
        let size = u32::from_be_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
        if size < 8 || pos + size > body.len() {
            break;
        }
        if &body[pos + 4..pos + 8] == b"esds" {
            return esds_aac_lc_info(&body[pos + 8..pos + size]);
        }
        pos += size;
    }
    None
}

fn read_mp4_descr_len(data: &[u8], pos: &mut usize) -> Option<usize> {
    let mut len = 0usize;
    for _ in 0..4 {
        let byte = *data.get(*pos)?;
        *pos += 1;
        len = (len << 7) | usize::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            return Some(len);
        }
    }
    None
}

fn esds_aac_lc_info(esds_payload: &[u8]) -> Option<(u8, usize)> {
    if esds_payload.len() < 12 {
        return None;
    }
    let mut pos = 4; // skip version/flags
    while pos < esds_payload.len() {
        let tag = esds_payload[pos];
        pos += 1;
        let len = read_mp4_descr_len(esds_payload, &mut pos)?;
        let end = pos.saturating_add(len);
        if end > esds_payload.len() {
            return None;
        }
        if tag == 0x03 {
            // ES_Descriptor
            if pos + 3 > end {
                return None;
            }
            let flags = esds_payload[pos + 2];
            pos += 3;
            if flags & 0x80 != 0 {
                pos += 2;
            }
            if flags & 0x40 != 0 {
                let &url_len = esds_payload.get(pos)?;
                pos += 1 + usize::from(url_len);
            }
            if flags & 0x20 != 0 {
                pos += 2;
            }
            while pos < end {
                let sub_tag = esds_payload[pos];
                pos += 1;
                let sub_len = read_mp4_descr_len(esds_payload, &mut pos)?;
                let sub_end = pos.saturating_add(sub_len);
                if sub_end > end {
                    return None;
                }
                if sub_tag == 0x04 {
                    // DecoderConfigDescriptor: objectTypeIndication == 0x40 (MPEG-4 Audio)
                    if pos + 13 > sub_end || esds_payload[pos] != 0x40 {
                        return None;
                    }
                    pos += 13;
                    while pos < sub_end {
                        let dsi_tag = esds_payload[pos];
                        pos += 1;
                        let dsi_len = read_mp4_descr_len(esds_payload, &mut pos)?;
                        let dsi_end = pos.saturating_add(dsi_len);
                        if dsi_end > sub_end {
                            return None;
                        }
                        if dsi_tag == 0x05 {
                            // Plain 2-byte AAC-LC AudioSpecificConfig (objectType=2, 1024 samples,
                            // standard sample rate index 0..=11, mono or stereo, no extensions).
                            if dsi_len != 2 {
                                return None;
                            }
                            let b0 = esds_payload[pos];
                            let b1 = esds_payload[pos + 1];
                            let obj_type = b0 >> 3;
                            let freq_idx = usize::from(((b0 & 0x07) << 1) | (b1 >> 7));
                            let channels = (b1 >> 3) & 0x0F;
                            let gas_flags = b1 & 0x07;
                            if obj_type == 2
                                && freq_idx < AAC_LONG_MAX_SFB.len()
                                && matches!(channels, 1 | 2)
                                && gas_flags == 0
                            {
                                return Some((channels, AAC_LONG_MAX_SFB[freq_idx]));
                            }
                            return None;
                        }
                        pos = dsi_end;
                    }
                    return None;
                }
                pos = sub_end;
            }
            return None;
        }
        pos = end;
    }
    None
}

fn read_aac_bits(data: &[u8], pos: &mut usize, count: usize) -> Option<usize> {
    let end = pos.checked_add(count)?;
    if end > data.len().checked_mul(8)? {
        return None;
    }
    let mut value = 0;
    for bit in *pos..end {
        value = (value << 1) | usize::from((data[bit / 8] >> (7 - bit % 8)) & 1);
    }
    *pos = end;
    Some(value)
}

fn parse_zero_spectrum_ics(pkt: &[u8], pos: &mut usize, bands: usize) -> Option<()> {
    if bands != 0 {
        if read_aac_bits(pkt, pos, 4)? != 0 {
            return None; // only one ZERO_HCB section covering every band
        }
        let length = read_aac_bits(pkt, pos, 5)?;
        let length = if length == 31 { 31 + read_aac_bits(pkt, pos, 5)? } else { length };
        if length != bands {
            return None;
        }
    }
    if read_aac_bits(pkt, pos, 1)? != 0 {
        return None; // pulse data
    }
    if read_aac_bits(pkt, pos, 1)? != 0 {
        let filters = read_aac_bits(pkt, pos, 2)?;
        if filters != 0 {
            let resolution = 3 + read_aac_bits(pkt, pos, 1)?;
            for _ in 0..filters {
                read_aac_bits(pkt, pos, 6)?; // length
                let order = read_aac_bits(pkt, pos, 5)?;
                if order > 12 {
                    return None;
                }
                if order != 0 {
                    read_aac_bits(pkt, pos, 1)?; // direction
                    let width = resolution - read_aac_bits(pkt, pos, 1)?;
                    for _ in 0..order {
                        read_aac_bits(pkt, pos, width)?;
                    }
                }
            }
        }
    }
    if read_aac_bits(pkt, pos, 1)? != 0 {
        return None; // gain control
    }
    Some(())
}

/// Recognize a single long-window AAC-LC mono (`ID_SCE`) or stereo (`ID_CPE`) element
/// with no coded spectrum. Walk forward from the element boundary; never search inside
/// opaque payloads.
fn strip_aac_ext_fill_data(pkt: &[u8], channels: u8, max_sfb_limit: usize) -> Option<Vec<u8>> {
    let mut pos = 0;
    match channels {
        1 => {
            // ID_SCE (000), tag 0 (0000).
            if read_aac_bits(pkt, &mut pos, 7)? != 0 {
                return None;
            }
            read_aac_bits(pkt, &mut pos, 8)?; // global_gain
            // ics_info: reserved 0, ONLY_LONG_SEQUENCE (00).
            if read_aac_bits(pkt, &mut pos, 3)? != 0 {
                return None;
            }
            read_aac_bits(pkt, &mut pos, 1)?; // window shape
            let bands = read_aac_bits(pkt, &mut pos, 6)?;
            if bands > max_sfb_limit || read_aac_bits(pkt, &mut pos, 1)? != 0 {
                return None; // invalid max_sfb or predictor_data_present
            }
            parse_zero_spectrum_ics(pkt, &mut pos, bands)?;
        }
        2 => {
            // ID_CPE (001), tag 0 (0000), common_window (1), reserved (0), ONLY_LONG_SEQUENCE (00).
            if read_aac_bits(pkt, &mut pos, 11)? != 0x108 {
                return None;
            }
            read_aac_bits(pkt, &mut pos, 1)?; // window shape
            let bands = read_aac_bits(pkt, &mut pos, 6)?;
            if bands > max_sfb_limit
                || read_aac_bits(pkt, &mut pos, 1)? != 0
                || !matches!(read_aac_bits(pkt, &mut pos, 2)?, 0 | 2)
            {
                return None; // predictor, explicit MS mask or reserved mode
            }
            for _ in 0..2 {
                read_aac_bits(pkt, &mut pos, 8)?; // global_gain
                parse_zero_spectrum_ics(pkt, &mut pos, bands)?;
            }
        }
        _ => return None,
    }
    let start = pos;
    let mut total = 0;
    loop {
        match read_aac_bits(pkt, &mut pos, 3)? {
            7 => break, // ID_END
            6 => {}     // ID_FIL
            _ => return None,
        }
        let count = match read_aac_bits(pkt, &mut pos, 4)? {
            15 => 14 + read_aac_bits(pkt, &mut pos, 8)?,
            n => n,
        };
        if count == 0 {
            return None;
        }
        // Accept ISO/IEC 14496-3 EXT_FILL_DATA (0x10 + 0xa5...) and Apple CoreAudio EXT_FILL
        // (0x00 + 0x00...), both defined strictly as decoder-ignored padding bytes.
        let fill_byte = match read_aac_bits(pkt, &mut pos, 8)? {
            0x10 => 0xa5,
            0x00 => 0x00,
            _ => return None,
        };
        for _ in 1..count {
            if read_aac_bits(pkt, &mut pos, 8)? != fill_byte {
                return None;
            }
        }
        total += count;
    }
    let remaining = pkt.len().checked_mul(8)? - pos;
    if total < 16 || remaining >= 8 || read_aac_bits(pkt, &mut pos, remaining)? != 0 {
        return None;
    }
    let mut out = pkt[..(start + 3).div_ceil(8)].to_vec();
    for bit in start..out.len() * 8 {
        let mask = 1 << (7 - bit % 8);
        if bit < start + 3 {
            out[bit / 8] |= mask;
        } else {
            out[bit / 8] &= !mask;
        }
    }
    Some(out)
}

#[derive(Default)]
struct Boxes(Vec<u8>);

impl Boxes {
    fn bytes(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    fn u16(&mut self, value: u16) {
        self.bytes(&value.to_be_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_be_bytes());
    }

    fn u32s(&mut self, values: &[u32]) {
        for &value in values {
            self.u32(value);
        }
    }

    fn boxed(
        &mut self,
        kind: &[u8; 4],
        contents: impl FnOnce(&mut Self) -> Result<(), EncodeError>,
    ) -> Result<(), EncodeError> {
        let start = self.0.len();
        self.u32(0);
        self.bytes(kind);
        contents(self)?;
        let size = u32::try_from(self.0.len() - start).map_err(|_| EncodeError::ContainerSize)?;
        self.0[start..start + 4].copy_from_slice(&size.to_be_bytes());
        Ok(())
    }
}

pub(super) fn movie(
    settings: VideoSettings,
    configuration: &[u8],
    sample_sizes: &[u32],
    sync_samples: &[u32],
    composition_offsets: &[i32],
) -> Result<Vec<u8>, EncodeError> {
    movie_with_extras(
        settings,
        configuration,
        sample_sizes,
        sync_samples,
        composition_offsets,
        (FILE_TYPE.len() + 16) as u64,
        &[],
        &ContainerMetadata::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn movie_with_extras(
    settings: VideoSettings,
    configuration: &[u8],
    sample_sizes: &[u32],
    sync_samples: &[u32],
    composition_offsets: &[i32],
    video_chunk_offset: u64,
    audio_chunk_offsets: &[u64],
    extras: &ContainerMetadata,
) -> Result<Vec<u8>, EncodeError> {
    if sample_sizes.len() > (u32::MAX as usize - 4096) / 8 {
        return Err(EncodeError::ContainerSize);
    }
    if audio_chunk_offsets.len() != extras.audio_tracks.len() {
        return Err(EncodeError::ContainerSize);
    }
    let count = sample_sizes.len() as u32;
    let video_timescale = settings.frame_rate_num.max(1);
    let video_duration = u64::from(count) * u64::from(settings.frame_rate_den);
    // Use the source movie timescale when any remuxed audio track carries an edit list so
    // segment durations (start delays, priming offsets) survive with zero rounding drift.
    let movie_timescale = extras
        .audio_tracks
        .iter()
        .find_map(|a| (!a.edit_list.is_empty() && a.source_movie_timescale > 0).then_some(a.source_movie_timescale))
        .unwrap_or(video_timescale);
    let video_tkhd_duration = scale_duration(video_duration, video_timescale, movie_timescale);
    let mut movie_duration = video_tkhd_duration;
    for audio in &extras.audio_tracks {
        let audio_tkhd = audio_track_movie_duration(audio, movie_timescale);
        movie_duration = movie_duration.max(audio_tkhd);
    }
    let rotation = if extras.rotation != Rotation::Deg0 {
        extras.rotation
    } else {
        settings.rotation
    };
    let next_track_id = 2 + extras.audio_tracks.len() as u32;
    let mut boxes = Boxes::default();
    boxes.boxed(b"moov", |moov| {
        moov.boxed(b"mvhd", |b| {
            b.u32(1 << 24); // Version 1 timestamps.
            b.u64(extras.creation_time); // Creation time.
            b.u64(extras.modification_time); // Modification time.
            b.u32(movie_timescale);
            b.u64(movie_duration);
            b.u32(0x10000); // Playback rate.
            b.u16(0x100); // Volume.
            b.bytes(&[0; 10]);
            b.u32s(&IDENTITY_MATRIX);
            b.bytes(&[0; 24]);
            b.u32(next_track_id);
            Ok(())
        })?;
        moov.boxed(b"trak", |trak| {
            trak.boxed(b"tkhd", |b| {
                b.u32((1 << 24) | 7);
                b.u64(extras.video_creation_time);
                b.u64(extras.video_modification_time);
                b.u32s(&[1, 0]); // Track ID and reserved.
                b.u64(video_tkhd_duration);
                b.bytes(&[0; 16]);
                b.u32s(&rotation.tkhd_matrix());
                b.u32s(&[settings.width << 16, settings.height << 16]);
                Ok(())
            })?;
            trak.boxed(b"mdia", |mdia| {
                mdia.boxed(b"mdhd", |b| {
                    b.u32(1 << 24);
                    b.u64(extras.video_media_creation_time);
                    b.u64(extras.video_media_modification_time);
                    b.u32(settings.frame_rate_num);
                    b.u64(video_duration);
                    b.u16(0x55c4); // ISO 639 'und'.
                    b.u16(0);
                    Ok(())
                })?;
                mdia.boxed(b"hdlr", |b| {
                    b.u32s(&[0, 0]);
                    b.bytes(b"vide");
                    b.bytes(&[0; 12]);
                    b.bytes(b"Tinyto Video\0");
                    Ok(())
                })?;
                mdia.boxed(b"minf", |minf| {
                    minf.boxed(b"vmhd", |b| {
                        b.u32s(&[1, 0, 0]);
                        Ok(())
                    })?;
                    minf.boxed(b"dinf", |dinf| {
                        dinf.boxed(b"dref", |dref| {
                            dref.u32s(&[0, 1]);
                            dref.boxed(b"url ", |b| {
                                b.u32(1); // The media is in this file.
                                Ok(())
                            })
                        })
                    })?;
                    minf.boxed(b"stbl", |stbl| {
                        stbl.boxed(b"stsd", |stsd| {
                            stsd.u32s(&[0, 1]);
                            stsd.boxed(b"hvc1", |b| sample_entry(b, settings, configuration))
                        })?;
                        stbl.boxed(b"stts", |b| {
                            b.u32s(&[0, 1, count, settings.frame_rate_den]);
                            Ok(())
                        })?;
                        if !composition_offsets.is_empty() {
                            stbl.boxed(b"ctts", |b| {
                                let mut runs: Vec<(u32, i32)> = Vec::new();
                                for &offset in composition_offsets {
                                    if let Some(last) = runs.last_mut().filter(|(_, v)| *v == offset) {
                                        last.0 += 1;
                                    } else {
                                        runs.push((1, offset));
                                    }
                                }
                                b.u32s(&[1 << 24, runs.len() as u32]);
                                for (run, offset) in runs {
                                    b.u32s(&[run, offset as u32]);
                                }
                                Ok(())
                            })?;
                        }
                        stbl.boxed(b"stsc", |b| {
                            b.u32s(&[0, 1, 1, count, 1]);
                            Ok(())
                        })?;
                        write_sample_sizes(stbl, sample_sizes)?;
                        write_chunk_offsets(stbl, &[video_chunk_offset])?;
                        stbl.boxed(b"stss", |b| {
                            b.u32s(&[0, sync_samples.len() as u32]);
                            b.u32s(sync_samples);
                            Ok(())
                        })
                    })
                })
            })
        })?;
        for (idx, (audio, &chunk_offset)) in extras
            .audio_tracks
            .iter()
            .zip(audio_chunk_offsets.iter())
            .enumerate()
        {
            write_audio_track(moov, 2 + idx as u32, movie_timescale, audio, chunk_offset)?;
        }
        for udta in &extras.udta_boxes {
            moov.bytes(udta);
        }
        Ok(())
    })?;
    Ok(boxes.0)
}

fn write_sample_sizes(stbl: &mut Boxes, sample_sizes: &[u32]) -> Result<(), EncodeError> {
    let count = u32::try_from(sample_sizes.len()).map_err(|_| EncodeError::ContainerSize)?;
    let uniform = sample_sizes
        .first()
        .copied()
        .filter(|&first| first != 0 && sample_sizes.iter().all(|&s| s == first));
    stbl.boxed(b"stsz", |b| {
        if let Some(size) = uniform {
            b.u32s(&[0, size, count]);
        } else {
            b.u32s(&[0, 0, count]);
            b.u32s(sample_sizes);
        }
        Ok(())
    })
}

fn write_chunk_offsets(stbl: &mut Boxes, offsets: &[u64]) -> Result<(), EncodeError> {
    let count = u32::try_from(offsets.len()).map_err(|_| EncodeError::ContainerSize)?;
    if offsets.iter().all(|&offset| offset <= u64::from(u32::MAX)) {
        stbl.boxed(b"stco", |b| {
            b.u32s(&[0, count]);
            for &offset in offsets {
                b.u32(offset as u32);
            }
            Ok(())
        })
    } else {
        stbl.boxed(b"co64", |b| {
            b.u32s(&[0, count]);
            for &offset in offsets {
                b.u64(offset);
            }
            Ok(())
        })
    }
}

fn scale_duration(duration: u64, from_timescale: u32, to_timescale: u32) -> u64 {
    if from_timescale == 0 || from_timescale == to_timescale {
        return duration;
    }
    let num = u128::from(duration) * u128::from(to_timescale);
    let den = u128::from(from_timescale);
    u64::try_from((num + den / 2) / den).unwrap_or(u64::MAX)
}

fn audio_track_movie_duration(audio: &AudioTrack, movie_timescale: u32) -> u64 {
    if !audio.edit_list.is_empty() && audio.source_movie_timescale > 0 {
        audio.edit_list.iter().fold(0u64, |acc, entry| {
            acc.saturating_add(scale_duration(
                entry.segment_duration,
                audio.source_movie_timescale,
                movie_timescale,
            ))
        })
    } else if audio.timescale > 0 {
        u64::try_from(
            (u128::from(audio.duration) * u128::from(movie_timescale))
                .div_ceil(u128::from(audio.timescale)),
        )
        .unwrap_or(audio.duration)
    } else {
        audio.duration
    }
}

fn write_audio_track(
    moov: &mut Boxes,
    track_id: u32,
    movie_timescale: u32,
    audio: &AudioTrack,
    first_chunk_offset: u64,
) -> Result<(), EncodeError> {
    let sample_count = u32::try_from(audio.sample_sizes.len()).map_err(|_| EncodeError::ContainerSize)?;
    let mut remaining_sizes = audio.sample_sizes.as_slice();
    let mut chunk_offsets = Vec::with_capacity(audio.sample_description_runs.len());
    let mut offset = first_chunk_offset;
    for &(count, _) in &audio.sample_description_runs {
        let (chunk_sizes, rest) = remaining_sizes
            .split_at_checked(count as usize)
            .ok_or(EncodeError::ContainerSize)?;
        remaining_sizes = rest;
        chunk_offsets.push(offset);
        let bytes = chunk_sizes.iter().map(|&size| u64::from(size)).sum::<u64>();
        offset = offset.checked_add(bytes).ok_or(EncodeError::ContainerSize)?;
    }
    if !remaining_sizes.is_empty() || offset - first_chunk_offset != audio.samples_data.len() as u64
    {
        return Err(EncodeError::ContainerSize);
    }
    let tkhd_duration = audio_track_movie_duration(audio, movie_timescale);
    moov.boxed(b"trak", |trak| {
        trak.boxed(b"tkhd", |b| {
            b.u32((1 << 24) | (audio.tkhd_flags & 0x00ff_ffff));
            b.u64(audio.tkhd_creation_time);
            b.u64(audio.tkhd_modification_time);
            b.u32s(&[track_id, 0]);
            b.u64(tkhd_duration);
            b.bytes(&[0; 8]);
            b.u16(audio.layer);
            b.u16(audio.alternate_group);
            b.u16(audio.volume);
            b.u16(0);
            b.u32s(&IDENTITY_MATRIX);
            b.u32s(&[0, 0]);
            Ok(())
        })?;
        if !audio.edit_list.is_empty() && audio.source_movie_timescale > 0 {
            let entry_count = u32::try_from(audio.edit_list.len()).map_err(|_| EncodeError::ContainerSize)?;
            trak.boxed(b"edts", |edts| {
                edts.boxed(b"elst", |b| {
                    b.u32(1 << 24); // Version 1 (64-bit segment_duration and media_time).
                    b.u32(entry_count);
                    for entry in &audio.edit_list {
                        let seg_dur = scale_duration(
                            entry.segment_duration,
                            audio.source_movie_timescale,
                            movie_timescale,
                        );
                        b.u64(seg_dur);
                        b.bytes(&entry.media_time.to_be_bytes());
                        b.bytes(&entry.media_rate_integer.to_be_bytes());
                        b.bytes(&entry.media_rate_fraction.to_be_bytes());
                    }
                    Ok(())
                })
            })?;
        }
        trak.boxed(b"mdia", |mdia| {
            mdia.boxed(b"mdhd", |b| {
                b.u32(1 << 24);
                b.u64(audio.mdhd_creation_time);
                b.u64(audio.mdhd_modification_time);
                b.u32(audio.timescale);
                b.u64(audio.duration);
                b.u16(audio.language);
                b.u16(0);
                Ok(())
            })?;
            if let Some(elng) = &audio.elng_box {
                mdia.bytes(elng);
            }
            mdia.boxed(b"hdlr", |b| {
                b.u32s(&[0, 0]);
                b.bytes(b"soun");
                b.bytes(&[0; 12]);
                b.bytes(b"Tinyto Audio\0");
                Ok(())
            })?;
            mdia.boxed(b"minf", |minf| {
                minf.boxed(b"smhd", |b| {
                    b.u32s(&[0, 0]);
                    Ok(())
                })?;
                minf.boxed(b"dinf", |dinf| {
                    dinf.boxed(b"dref", |dref| {
                        dref.u32s(&[0, 1]);
                        dref.boxed(b"url ", |b| {
                            b.u32(1);
                            Ok(())
                        })
                    })
                })?;
                minf.boxed(b"stbl", |stbl| {
                    stbl.boxed(b"stsd", |b| {
                        b.bytes(&audio.stsd_payload);
                        Ok(())
                    })?;
                    stbl.boxed(b"stts", |b| {
                        b.u32s(&[0, audio.stts.len() as u32]);
                        for &(count, delta) in &audio.stts {
                            b.u32s(&[count, delta]);
                        }
                        Ok(())
                    })?;
                    if let Some(ctts) = &audio.ctts_payload {
                        stbl.boxed(b"ctts", |b| {
                            b.bytes(ctts);
                            Ok(())
                        })?;
                    }
                    stbl.boxed(b"stsc", |b| {
                        b.u32s(&[0, audio.sample_description_runs.len() as u32]);
                        for (index, &(count, description)) in
                            audio.sample_description_runs.iter().enumerate()
                        {
                            b.u32s(&[index as u32 + 1, count, description]);
                        }
                        Ok(())
                    })?;
                    let _ = sample_count;
                    write_sample_sizes(stbl, &audio.sample_sizes)?;
                    write_chunk_offsets(stbl, &chunk_offsets)
                })
            })
        })
    })
}

fn sample_entry(
    b: &mut Boxes,
    settings: VideoSettings,
    configuration: &[u8],
) -> Result<(), EncodeError> {
    b.bytes(&[0; 6]);
    b.u16(1); // Data reference index.
    b.bytes(&[0; 16]);
    b.u16(settings.width as u16);
    b.u16(settings.height as u16);
    b.u32s(&[0x480000, 0x480000, 0]);
    b.u16(1); // One frame per sample.
    b.bytes(&[0; 32]); // Compressor name.
    b.u16(24); // Colour depth field for a normal colour VisualSampleEntry.
    b.u16(u16::MAX);
    b.boxed(b"hvcC", |b| {
        b.bytes(configuration);
        Ok(())
    })?;
    b.boxed(b"colr", |b| {
        b.bytes(b"nclx");
        let color = settings.color();
        b.u16(color.primaries);
        b.u16(color.transfer);
        b.u16(color.matrix);
        b.bytes(&[if color.full_range { 0x80 } else { 0x00 }]);
        Ok(())
    })
}

/// Faststart for the encoder's own ftyp | mdat | moov layout. Read only the
/// index into memory and copy media directly from the selected pass.
pub(crate) fn write_faststart(
    mut input: impl std::io::Read + std::io::Seek,
    mut output: impl std::io::Write,
) -> Result<(), EncodeError> {
    use std::io::{Read, SeekFrom};
    fn atom_bounds(buf: &[u8], off: usize, limit: usize) -> Option<([u8; 4], usize, usize)> {
        if off + 8 > limit {
            return None;
        }
        let sz32 = u32::from_be_bytes(buf[off..off + 4].try_into().ok()?) as usize;
        let kind: [u8; 4] = buf[off + 4..off + 8].try_into().ok()?;
        let (hdr, size) = if sz32 == 1 {
            if off + 16 > limit {
                return None;
            }
            let sz64 = u64::from_be_bytes(buf[off + 8..off + 16].try_into().ok()?);
            (16, usize::try_from(sz64).ok()?)
        } else if sz32 == 0 {
            (8, limit - off)
        } else {
            (8, sz32)
        };
        if size < hdr || off + size > limit {
            return None;
        }
        Some((kind, off + hdr, off + size))
    }

    fn shift_chunk_offsets(
        buf: &mut [u8],
        start: usize,
        end: usize,
        delta: u64,
    ) -> Result<(), EncodeError> {
        let mut off = start;
        while let Some((kind, payload_start, atom_end)) = atom_bounds(buf, off, end) {
            match &kind {
                b"trak" | b"mdia" | b"minf" | b"stbl" => {
                    shift_chunk_offsets(buf, payload_start, atom_end, delta)?;
                }
                b"stco" => {
                    if payload_start + 8 > atom_end {
                        return Err(EncodeError::ContainerSize);
                    }
                    let count = u32::from_be_bytes(
                        buf[payload_start + 4..payload_start + 8].try_into().unwrap(),
                    ) as usize;
                    if payload_start + 8 + count * 4 > atom_end {
                        return Err(EncodeError::ContainerSize);
                    }
                    for i in 0..count {
                        let pos = payload_start + 8 + i * 4;
                        let old = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap());
                        let new = u32::try_from(u64::from(old).saturating_add(delta))
                            .map_err(|_| EncodeError::ContainerSize)?;
                        buf[pos..pos + 4].copy_from_slice(&new.to_be_bytes());
                    }
                }
                b"co64" => {
                    if payload_start + 8 > atom_end {
                        return Err(EncodeError::ContainerSize);
                    }
                    let count = u32::from_be_bytes(
                        buf[payload_start + 4..payload_start + 8].try_into().unwrap(),
                    ) as usize;
                    if payload_start + 8 + count * 8 > atom_end {
                        return Err(EncodeError::ContainerSize);
                    }
                    for i in 0..count {
                        let pos = payload_start + 8 + i * 8;
                        let old = u64::from_be_bytes(buf[pos..pos + 8].try_into().unwrap());
                        let new = old.checked_add(delta).ok_or(EncodeError::ContainerSize)?;
                        buf[pos..pos + 8].copy_from_slice(&new.to_be_bytes());
                    }
                }
                _ => {}
            }
            off = atom_end;
        }
        Ok(())
    }

    let len = input.seek(SeekFrom::End(0))?;
    let start = FILE_TYPE.len() as u64;
    input.seek(SeekFrom::Start(start))?;
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    if &header[4..] != b"mdat" { return Err(EncodeError::ContainerSize); }
    let size = u32::from_be_bytes(header[..4].try_into().unwrap());
    let media_len = match size {
        1 => {
            input.read_exact(&mut header)?;
            let extended = u64::from_be_bytes(header);
            if extended < 16 { return Err(EncodeError::ContainerSize); }
            extended
        }
        8.. => u64::from(size),
        _ => return Err(EncodeError::ContainerSize),
    };
    let index_at = start.checked_add(media_len).ok_or(EncodeError::ContainerSize)?;
    let index_len = len.checked_sub(index_at).ok_or(EncodeError::ContainerSize)?;
    // movie_with_extras builds a single, regular (32-bit) moov box.
    if !(8..=u64::from(u32::MAX)).contains(&index_len) {
        return Err(EncodeError::ContainerSize);
    }
    input.seek(SeekFrom::Start(index_at))?;
    input.read_exact(&mut header)?;
    if &header[4..] != b"moov" || u64::from(u32::from_be_bytes(header[..4].try_into().unwrap())) != index_len {
        return Err(EncodeError::ContainerSize);
    }
    let mut payload = vec![0; index_len as usize - 8];
    input.read_exact(&mut payload)?;
    shift_chunk_offsets(&mut payload, 0, index_len as usize - 8, index_len)?;
    output.write_all(FILE_TYPE)?;
    output.write_all(&header)?;
    output.write_all(&payload)?;
    input.seek(SeekFrom::Start(start))?;
    if std::io::copy(&mut input.take(media_len), &mut output)? != media_len {
        return Err(EncodeError::ContainerSize);
    }
    Ok(())
}

#[cfg(test)]
mod aac_fill_tests {
    use super::*;

    fn build_padded_aac_packet(prefix_bits: &[(u32, usize)], fill_counts: &[usize], ext_type: u8) -> Vec<u8> {
        let mut bits = Vec::new();
        let push = |bits: &mut Vec<u8>, val: u32, width: usize| {
            for i in (0..width).rev() {
                bits.push(((val >> i) & 1) as u8);
            }
        };
        for &(val, width) in prefix_bits {
            push(&mut bits, val, width);
        }
        for &cnt in fill_counts {
            push(&mut bits, 6, 3); // ID_FIL
            // Exercise the zero-valued escape as well as ordinary counts.
            if cnt < 14 {
                push(&mut bits, cnt as u32, 4);
            } else {
                push(&mut bits, 15, 4);
                push(&mut bits, (cnt - 14) as u32, 8);
            }
            push(&mut bits, u32::from(ext_type), 4);
            push(&mut bits, 0, 4); // fill_nibble
            for _ in 0..cnt - 1 {
                push(&mut bits, 0xA5, 8);
            }
        }
        push(&mut bits, 7, 3); // ID_END
        while bits.len() % 8 != 0 {
            bits.push(0);
        }
        bits.chunks(8)
            .map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b))
            .collect()
    }

    #[test]
    fn strips_only_fills_after_a_complete_zero_spectrum_pair() {
        let prefix = [(0x21100460, 32), (0x460, 11)];
        let padded = build_padded_aac_packet(&prefix, &[14, 269, 269, 40], 1);
        let expected = build_padded_aac_packet(&prefix, &[], 1);
        assert_eq!(strip_aac_ext_fill_data(&padded, 2, 49), Some(expected));
        assert!(strip_aac_ext_fill_data(&padded, 1, 49).is_none());
        for n in 0..padded.len() {
            assert!(strip_aac_ext_fill_data(&padded[..n], 2, 49).is_none());
        }
        let mut ancillary = prefix.to_vec();
        // ID_DSE, tag 0, byte aligned, 18 bytes containing a FIL lookalike.
        ancillary.extend([(0x81, 8), (18, 8), (0, 6)]);
        assert!(strip_aac_ext_fill_data(&build_padded_aac_packet(&ancillary, &[16], 1), 2, 49).is_none());
        let mut invalid = padded;
        invalid.push(0);
        assert!(strip_aac_ext_fill_data(&invalid, 2, 49).is_none());
    }

    #[test]
    fn strips_fills_after_complete_zero_spectrum_mono_sce() {
        // ID_SCE(000), tag(0000), global_gain(0x80), reserved+ONLY_LONG(000), shape(0),
        // max_sfb(0), predictor(0), pulse(0), tns(0), gain(0) = 29 bits.
        let prefix = [(0x00, 7), (0x80, 8), (0x00, 14)];
        let padded = build_padded_aac_packet(&prefix, &[64, 128], 1);
        let expected = build_padded_aac_packet(&prefix, &[], 1);
        assert_eq!(strip_aac_ext_fill_data(&padded, 1, 49), Some(expected));
        assert!(strip_aac_ext_fill_data(&padded, 2, 49).is_none());
    }

    #[test]
    fn rejects_truncated_or_extended_audio_config() {
        let mut esds = vec![0, 0, 0, 0, 3, 22, 0, 1, 0, 4, 17, 0x40];
        esds.extend_from_slice(&[0; 12]);
        esds.extend_from_slice(&[5, 2, 0x11, 0x90]);
        assert_eq!(esds_aac_lc_info(&esds), Some((2, 49)));
        for len in 0..esds.len() {
            assert!(esds_aac_lc_info(&esds[..len]).is_none());
        }
        esds[27] = 0x88; // 48 kHz mono AAC-LC
        assert_eq!(esds_aac_lc_info(&esds), Some((1, 49)));
        esds[27] = 0xB0; // 6 channels (5.1) -> unsupported
        assert!(esds_aac_lc_info(&esds).is_none());
        esds[27] = 0x91; // extensionFlag != 0 -> unsupported
        assert!(esds_aac_lc_info(&esds).is_none());
        esds[27] = 0x90;
        esds[25] = 0x80; // multi-byte length crossing the parent boundary
        esds[26] = 2;
        esds[10] = 15;
        assert!(esds_aac_lc_info(&esds).is_none());
    }

    #[test]
    fn preserves_sbr_or_non_fill_extension_elements() {
        let prefix = [(0x21100460, 32), (0x460, 11)];
        let sbr = build_padded_aac_packet(&prefix, &[32], 13); // EXT_SBR_DATA
        assert!(strip_aac_ext_fill_data(&sbr, 2, 49).is_none());
        let drc = build_padded_aac_packet(&prefix, &[32], 11); // EXT_DYNAMIC_RANGE
        assert!(strip_aac_ext_fill_data(&drc, 2, 49).is_none());
        let tiny = build_padded_aac_packet(&prefix, &[8], 1); // below 16-byte safety threshold
        assert!(strip_aac_ext_fill_data(&tiny, 2, 49).is_none());
    }
}
