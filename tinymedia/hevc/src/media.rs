//! An HEVC video encoder for progressive SDR 8-bit 4:2:0 frames.
//! The input planes use BT.709 primaries and matrix, video range, square
//! pixels, and left-sited chroma.

#[path = "media/mp4.rs"]
pub(crate) mod mp4;
#[path = "media/remux.rs"]
pub mod remux;
#[path = "media/y4m.rs"]
pub(crate) mod y4m;
#[cfg(r305_anchor_path)]
pub use y4m::inspect_anchor_paths;

pub use mp4::{AudioTrack, ContainerMetadata, EditListEntry};
pub use remux::{SourceTiming, extract_source_media, inspect_source_timing};
pub use y4m::{
    AnchorGroup, ReorderedOptions, VideoInfo, encode_reordered, encode_reordered_with_budget,
    encode_reordered_with_options, encode_y4m, encode_y4m_with_chroma_qp_offset,
};

use std::{
    error::Error,
    fmt,
    io::{self, Seek, SeekFrom, Write},
    num::NonZeroU8,
};
use crate::heic::{self, AdaptiveOptions, ChangedPicture, Color, VideoPictures};

/// Clockwise display rotation stored in the MP4 `tkhd` transformation matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rotation {
    #[default]
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Rotation {
    pub fn from_degrees(degrees: u16) -> Option<Self> {
        match degrees % 360 {
            0 => Some(Self::Deg0),
            90 => Some(Self::Deg90),
            180 => Some(Self::Deg180),
            270 => Some(Self::Deg270),
            _ => None,
        }
    }

    pub fn degrees(self) -> u16 {
        match self {
            Self::Deg0 => 0,
            Self::Deg90 => 90,
            Self::Deg180 => 180,
            Self::Deg270 => 270,
        }
    }

    pub fn tkhd_matrix(self) -> [u32; 9] {
        // Matches ISO-BMFF / FFmpeg displaymatrix convention (positive = CCW in displaymatrix).
        match self {
            Self::Deg0 => [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000],
            Self::Deg90 => [0, 0xffff_0000, 0, 0x0001_0000, 0, 0, 0, 0, 0x4000_0000],
            Self::Deg180 => [0xffff_0000, 0, 0, 0, 0xffff_0000, 0, 0, 0, 0x4000_0000],
            Self::Deg270 => [0, 0x0001_0000, 0, 0xffff_0000, 0, 0, 0, 0, 0x4000_0000],
        }
    }

    pub fn from_tkhd_matrix(m: [u32; 9]) -> Self {
        let a = m[0] as i32;
        let b = m[1] as i32;
        let c = m[3] as i32;
        let d = m[4] as i32;
        if a == 0 && b < 0 && c > 0 && d == 0 {
            Self::Deg90
        } else if a < 0 && b == 0 && c == 0 && d < 0 {
            Self::Deg180
        } else if a == 0 && b > 0 && c < 0 && d == 0 {
            Self::Deg270
        } else {
            Self::Deg0
        }
    }
}

/// Colour primaries / matrix profile signalled in both HEVC VUI and MP4 `colr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorSpace {
    #[default]
    Bt709,
    Srgb,
    Bt601,
    DisplayP3,
}

/// Sample value range signalled in both HEVC VUI and MP4 `colr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorRange {
    #[default]
    Limited,
    Full,
}

/// SDR transfer characteristic of the input samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Bt709,
    Srgb,
}

/// All samples have duration `frame_rate_den / frame_rate_num` seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoSettings {
    pub width: u32,
    pub height: u32,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub transfer: Transfer,
    pub qp: u8,
    pub rotation: Rotation,
    pub color_space: Option<ColorSpace>,
    pub color_range: ColorRange,
}

impl VideoSettings {
    pub fn color(self) -> Color {
        let full_range = self.color_range == ColorRange::Full;
        match self.color_space {
            Some(ColorSpace::Bt709) => Color { primaries: 1, transfer: 1, matrix: 1, full_range },
            Some(ColorSpace::Srgb) => Color { primaries: 1, transfer: 13, matrix: 1, full_range },
            Some(ColorSpace::Bt601) => Color { primaries: 6, transfer: 6, matrix: 6, full_range },
            Some(ColorSpace::DisplayP3) => Color { primaries: 12, transfer: 13, matrix: 1, full_range },
            None => Color {
                primaries: 1,
                transfer: match self.transfer {
                    Transfer::Bt709 => 1,
                    Transfer::Srgb => 13,
                },
                matrix: 1,
                full_range,
            },
        }
    }

    fn luma_length(self) -> Result<usize, EncodeError> {
        let [w, h] = [self.width, self.height];
        // Bound the picture before the frame reader allocates the raster.
        // The adaptive encoder pads each axis to eight samples.
        if w == 0
            || h == 0
            || w % 2 != 0
            || h % 2 != 0
            || w > 4216
            || h > 4216
            || w.next_multiple_of(8) * h.next_multiple_of(8) > 2_228_224
        {
            return Err(EncodeError::Picture(heic::WriteError::Dimensions));
        }
        let coded_luma = u64::from(w.next_multiple_of(8) * h.next_multiple_of(8));
        if self.frame_rate_num == 0
            || self.frame_rate_den == 0
            || coded_luma * u64::from(self.frame_rate_num)
                > 133_693_440 * u64::from(self.frame_rate_den)
        {
            return Err(EncodeError::FrameRate);
        }
        if self.qp > 51 {
            return Err(EncodeError::Picture(heic::WriteError::Quantization));
        }
        Ok((w * h) as usize)
    }
}

#[derive(Debug)]
pub enum EncodeError {
    Io(io::Error),
    Picture(heic::WriteError),
    FrameRate,
    Y4m(&'static str),
    NonemptyOutput,
    EmptyVideo,
    ConfigurationChanged,
    ContainerSize,
    FailedWrite,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::Picture(error) => error.fmt(formatter),
            Self::FrameRate => formatter
                .write_str("invalid frame rate or HEVC level 4.1 sample-rate limit exceeded"),
            Self::Y4m(reason) => write!(formatter, "invalid or unsupported Y4M stream: {reason}"),
            Self::NonemptyOutput => formatter.write_str("MP4 output must be empty"),
            Self::EmptyVideo => formatter.write_str("video contains no frames"),
            Self::ConfigurationChanged => {
                formatter.write_str("HEVC configuration changed mid-track")
            }
            Self::ContainerSize => formatter.write_str("video exceeds an MP4 field limit"),
            Self::FailedWrite => formatter.write_str("the MP4 writer previously failed"),
        }
    }
}

impl Error for EncodeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Picture(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for EncodeError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<heic::WriteError> for EncodeError {
    fn from(error: heic::WriteError) -> Self {
        Self::Picture(error)
    }
}

/// Append pictures to a seekable MP4 file. Unchanged blocks reference the
/// preceding decoded picture, with periodic sync samples.
pub struct Encoder<W> {
    output: W,
    settings: VideoSettings,
    pictures: VideoPictures,
    sample_sizes: Vec<u32>,
    sync_samples: Vec<u32>,
    previous_planes: [Vec<u8>; 3],
    previous_idr: Vec<u8>,
    picture_order_count: u8,
    keyframe_interval: u8,
    motion_reference: bool,
    failed: bool,
}

enum Preview<'a> {
    Unavailable,
    Held,
    Changed([&'a [u8]; 3]),
}

impl<W: Write + Seek> Encoder<W> {
    pub fn new(output: W, settings: VideoSettings) -> Result<Self, EncodeError> {
        Self::new_with_chroma_qp_offset(output, settings, 0)
    }

    /// Offset Cb and Cr quantizers relative to luma by -12 to 12 QP steps.
    pub fn new_with_chroma_qp_offset(
        mut output: W,
        settings: VideoSettings,
        chroma_qp_offset: i8,
    ) -> Result<Self, EncodeError> {
        settings.luma_length()?;
        let mut options = AdaptiveOptions::default();
        options.picture.chroma_qp_offsets = [chroma_qp_offset; 2];
        let pictures = VideoPictures::new(
            settings.width,
            settings.height,
            settings.color(),
            settings.qp,
            options,
        )?;
        // Refresh long runs of repeated pictures for random access. The cap
        // also bounds the picture order count at very high frame rates.
        let keyframe_interval = (2 * u64::from(settings.frame_rate_num))
            .div_ceil(u64::from(settings.frame_rate_den))
            .min(120) as u8;
        if output.seek(SeekFrom::End(0))? != 0 {
            return Err(EncodeError::NonemptyOutput);
        }
        output.write_all(mp4::FILE_TYPE)?;
        output.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")?;
        Ok(Self {
            output,
            settings,
            pictures,
            sample_sizes: Vec::new(),
            sync_samples: Vec::new(),
            previous_planes: std::array::from_fn(|_| Vec::new()),
            previous_idr: Vec::new(),
            picture_order_count: 0,
            keyframe_interval,
            motion_reference: false,
            failed: false,
        })
    }

    /// Encode one picture from tightly packed planar Y, Cb and Cr.
    pub fn push_frame(&mut self, y: &[u8], cb: &[u8], cr: &[u8]) -> Result<(), EncodeError> {
        self.push_with_preview([y, cb, cr], false, |_| Ok(Preview::Unavailable))
    }

    fn push_with_preview<'a>(
        &mut self,
        planes: [&[u8]; 3],
        known_repeat: bool,
        preview: impl FnOnce(usize) -> Result<Preview<'a>, EncodeError>,
    ) -> Result<(), EncodeError> {
        if self.failed {
            return Err(EncodeError::FailedWrite);
        }
        if self.sample_sizes.len() == u32::MAX as usize {
            return Err(EncodeError::ContainerSize);
        }
        let repeats = known_repeat
            || !self.sample_sizes.is_empty()
                && self
                    .previous_planes
                    .iter()
                    .zip(planes)
                    .all(|(last, current)| last == current);
        let next_poc = self.picture_order_count + 1;
        let periodic_refresh = next_poc >= self.keyframe_interval;
        let candidate = if !self.sample_sizes.is_empty() && !periodic_refresh {
            let poc = NonZeroU8::new(next_poc).unwrap();
            if repeats {
                Some(ChangedPicture::Predicted {
                    sample: self.pictures.encode_repeat(poc)?,
                    motion_reference: self.motion_reference,
                })
            } else {
                self.pictures.encode_changed(
                    planes,
                    self.previous_planes.each_ref().map(Vec::as_slice),
                    poc,
                    self.motion_reference,
                )?
            }
        } else {
            None
        };
        let (predicted, motion_reference) = match candidate {
            Some(ChangedPicture::Predicted {
                sample,
                motion_reference,
            }) => (Some(sample), motion_reference),
            Some(ChangedPicture::MotionReference(sample)) => {
                self.previous_idr = sample;
                (None, true)
            }
            None => {
                let motion_reference = periodic_refresh && self.motion_reference;
                if !repeats || self.previous_idr.is_empty() {
                    self.previous_idr = if motion_reference {
                        self.pictures.encode_motion_reference(planes)?
                    } else {
                        // Read ahead only for new IDRs, and stop before the next
                        // periodic refresh could replace this reference.
                        let limit = usize::from(self.keyframe_interval - 1).min(6);
                        let upcoming = if limit > 0 && self.pictures.can_preview_scroll_seed(planes)
                        {
                            preview(limit)?
                        } else {
                            Preview::Unavailable
                        };
                        match upcoming {
                            Preview::Held => self.pictures.encode_held_idr(planes)?,
                            Preview::Changed(next) => {
                                match self.pictures.encode_scroll_seed(planes, next)? {
                                    Some(sample) => sample,
                                    None => self.pictures.encode_idr(planes)?,
                                }
                            }
                            Preview::Unavailable => self.pictures.encode_idr(planes)?,
                        }
                    };
                }
                (None, motion_reference)
            }
        };
        let sync = predicted.is_none();
        let sample = predicted.as_deref().unwrap_or(&self.previous_idr);
        let size = u32::try_from(sample.len()).map_err(|_| EncodeError::ContainerSize)?;
        if let Err(error) = self.output.write_all(sample) {
            self.failed = true;
            return Err(error.into());
        }
        self.sample_sizes.push(size);
        self.motion_reference = motion_reference;
        self.picture_order_count = if sync { 0 } else { next_poc };
        if sync {
            self.sync_samples.push(self.sample_sizes.len() as u32);
        }
        if !repeats {
            if !sync {
                self.previous_idr.clear();
            }
            for (last, current) in self.previous_planes.iter_mut().zip(planes) {
                last.clear();
                last.extend_from_slice(current);
            }
        }
        Ok(())
    }

    /// Complete the index and return the file positioned at its end.
    pub fn finish(self) -> Result<W, EncodeError> {
        self.finish_with_extras(&ContainerMetadata::default())
    }

    /// Complete the index with optional rotation, passthrough audio tracks, and `udta` boxes.
    pub fn finish_with_extras(mut self, extras: &ContainerMetadata) -> Result<W, EncodeError> {
        if self.failed {
            return Err(EncodeError::FailedWrite);
        }
        if self.sample_sizes.is_empty() {
            return Err(EncodeError::EmptyVideo);
        }
        let mdat_start = mp4::FILE_TYPE.len() as u64;
        let mut audio_offsets = Vec::with_capacity(extras.audio_tracks.len());
        for audio in &extras.audio_tracks {
            audio_offsets.push(self.output.stream_position()?);
            self.output.write_all(&audio.samples_data)?;
        }
        let end_of_media = self.output.stream_position()?;
        let mdat_size = end_of_media
            .checked_sub(mdat_start)
            .ok_or(EncodeError::ContainerSize)?;
        let index = mp4::movie_with_extras(
            self.settings,
            self.pictures.configuration(),
            &self.sample_sizes,
            &self.sync_samples,
            &[],
            mdat_start + 16,
            &audio_offsets,
            extras,
        )?;
        self.output.seek(SeekFrom::Start(mdat_start + 8))?;
        self.output.write_all(&mdat_size.to_be_bytes())?;
        self.output.seek(SeekFrom::Start(end_of_media))?;
        self.output.write_all(&index)?;
        self.output.flush()?;
        Ok(self.output)
    }
}
