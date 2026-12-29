//! Bounded readback for still JPEG XL codestreams.

mod afv;
mod entropy;
mod modular;
mod patches;
mod prefix;
mod transforms;
mod vardct;

use super::vardct::FrameOptions;
use super::{MAX_PIXELS, MAX_SIDE};
use std::{borrow::Cow, fmt};

const MAX_CODESTREAM: usize = 128 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    Unsupported,
    Dimensions,
    Truncated,
    Invalid,
    TrailingData,
    Allocation,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Unsupported => "unsupported JPEG XL coding tool",
            Self::Dimensions => "JPEG XL dimensions exceed the decoder limit",
            Self::Truncated => "truncated JPEG XL codestream",
            Self::Invalid => "invalid JPEG XL codestream",
            Self::TrailingData => "trailing data in JPEG XL stream",
            Self::Allocation => "could not allocate JPEG XL raster",
        })
    }
}

impl std::error::Error for DecodeError {}

#[derive(Debug, PartialEq, Eq)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub samples: Vec<u8>,
}

type Result<T> = std::result::Result<T, DecodeError>;

/// Reconstruct packed 8-bit sRGB or straight-alpha samples of one JPEG XL still.
///
/// Supports single-pass Modular and XYB VarDCT stills, including encoded-color
/// reference patches and VarDCT transforms through 64 pixels. Unsupported
/// coding tools and color metadata return an error.
pub fn decode(input: &[u8]) -> Result<Raster> {
    if input.len() > MAX_CODESTREAM {
        return Err(DecodeError::Dimensions);
    }
    let data = codestream(input)?;
    let mut bits = Bits::new(&data);
    let image = ImageHeader::read(&mut bits)?;
    let mut references = std::array::from_fn(|_| None);
    loop {
        let layout = Layout::read(&mut bits, image)?;
        let (streams, remaining) = read_sections(&mut bits, layout)?;
        if let Some(id) = layout.reference {
            if references[id].is_some() || streams.len() != 1 {
                return Err(DecodeError::Unsupported);
            }
            references[id] = Some(modular::read_reference(streams[0], layout)?);
            bits = Bits::new(remaining);
        } else {
            if !remaining.is_empty() {
                return Err(DecodeError::TrailingData);
            }
            if layout.placement.is_some()
                && (layout.patches || references.iter().any(Option::is_some))
            {
                return Err(DecodeError::Unsupported);
            }
            let raster = decode_still(layout, &streams, &references)?;
            return match layout.placement {
                Some(placement) => place_on_canvas(raster, placement),
                None => Ok(raster),
            };
        }
    }
}

fn place_on_canvas(raster: Raster, placement: super::Placement) -> Result<Raster> {
    let len = placement.width * placement.height * 4;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(len)
        .map_err(|_| DecodeError::Allocation)?;
    samples.resize(len, 0);
    let row_bytes = raster.width as usize * 4;
    for (offset, row) in raster.samples.chunks_exact(row_bytes).enumerate() {
        let at = 4 * ((placement.y + offset) * placement.width + placement.x);
        samples[at..][..row_bytes].copy_from_slice(row);
    }
    Ok(Raster {
        width: placement.width as u32,
        height: placement.height as u32,
        channels: 4,
        samples,
    })
}

fn read_sections<'a>(bits: &mut Bits<'a>, layout: Layout) -> Result<(Vec<&'a [u8]>, &'a [u8])> {
    let groups = layout.groups();
    let lf_groups = layout.lf_groups();
    let entries = if groups == 1 {
        1
    } else {
        groups + lf_groups + 2
    };
    let mut lengths = Vec::with_capacity(entries);
    for _ in 0..entries {
        let selector = bits.take(2)? as usize;
        let offset = [0, 1024, 17_408, 4_211_712][selector];
        lengths.push(offset + bits.take([10, 14, 22, 30][selector])? as usize);
    }
    bits.align()?;
    let mut remaining = bits.remainder();
    let mut streams = Vec::with_capacity(entries);
    for length in lengths {
        let (stream, after) = remaining
            .split_at_checked(length)
            .ok_or(DecodeError::Truncated)?;
        streams.push(stream);
        remaining = after;
    }
    Ok((streams, remaining))
}

fn decode_still(
    layout: Layout,
    streams: &[&[u8]],
    references: &patches::References,
) -> Result<Raster> {
    if let Some(options) = layout.vardct {
        return vardct::read(layout, options, streams, references);
    }
    let mut samples = Vec::new();
    let output_len = layout.width * layout.height * layout.channels;
    samples
        .try_reserve_exact(output_len)
        .map_err(|_| DecodeError::Allocation)?;
    samples.resize(output_len, 0);
    modular::read(layout, streams, references, &mut samples)?;
    let raster = Raster {
        width: layout.width as u32,
        height: layout.height as u32,
        channels: layout.channels as u8,
        samples,
    };
    if layout.upsampling == 1 {
        return Ok(raster);
    }
    super::resample::upsample(
        raster,
        layout.output_width,
        layout.output_height,
        layout.upsampling,
    )
}

pub(super) fn group_data(input: &[u8]) -> Result<(usize, &[u8])> {
    let mut bits = Bits::new(input);
    let image = ImageHeader::read(&mut bits)?;
    let layout = Layout::read(&mut bits, image)?;
    Ok((layout.group_side, bits.remainder()))
}

fn codestream(input: &[u8]) -> Result<Cow<'_, [u8]>> {
    const SIGNATURE: &[u8] = b"\0\0\0\x0cJXL \x0d\x0a\x87\x0a";
    if input.starts_with(&[0xff, 0x0a]) {
        return Ok(Cow::Borrowed(input));
    }
    let mut boxes = input.strip_prefix(SIGNATURE).ok_or(DecodeError::Invalid)?;
    let mut codestream = None;
    let mut fragments = Vec::new();
    let mut next_fragment = 0;
    let mut last_fragment = false;
    while !boxes.is_empty() {
        let header = boxes.first_chunk::<8>().ok_or(DecodeError::Truncated)?;
        let size = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let (size, header_size) = match size {
            0 => (boxes.len(), 8),
            1 => {
                let size = boxes.get(8..16).ok_or(DecodeError::Truncated)?;
                let size = u64::from_be_bytes(size.try_into().unwrap());
                (usize::try_from(size).map_err(|_| DecodeError::Invalid)?, 16)
            }
            _ => (size, 8),
        };
        if size < header_size {
            return Err(DecodeError::Invalid);
        }
        let (boxed, tail) = boxes.split_at_checked(size).ok_or(DecodeError::Truncated)?;
        let content = &boxed[header_size..];
        match &header[4..] {
            b"jxlc" if codestream.is_none() && next_fragment == 0 => {
                codestream = Some(content);
            }
            b"jxlp" if codestream.is_none() && !last_fragment => {
                let (index, payload) = content
                    .split_first_chunk::<4>()
                    .ok_or(DecodeError::Truncated)?;
                let index = u32::from_be_bytes(*index);
                if index & 0x7fff_ffff != next_fragment {
                    return Err(DecodeError::Invalid);
                }
                last_fragment = index >> 31 != 0;
                next_fragment += 1;
                fragments
                    .try_reserve(payload.len())
                    .map_err(|_| DecodeError::Allocation)?;
                fragments.extend_from_slice(payload);
            }
            b"jxlc" | b"jxlp" => return Err(DecodeError::Invalid),
            b"ftyp" | b"free" | b"Exif" | b"xml " | b"jumb" => {}
            _ => return Err(DecodeError::Unsupported),
        }
        boxes = tail;
    }
    match codestream {
        Some(codestream) => Ok(Cow::Borrowed(codestream)),
        None if last_fragment => Ok(Cow::Owned(fragments)),
        None if next_fragment != 0 => Err(DecodeError::Truncated),
        None => Err(DecodeError::Invalid),
    }
}

#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    output_width: usize,
    output_height: usize,
    upsampling: usize,
    xyb: bool,
    channels: usize,
    group_side: usize,
    vardct: Option<FrameOptions>,
    reference: Option<usize>,
    patches: bool,
    placement: Option<super::Placement>,
}

#[derive(Clone, Copy)]
struct ImageHeader {
    width: usize,
    height: usize,
    alpha: bool,
    xyb: bool,
}

impl ImageHeader {
    fn read(bits: &mut Bits<'_>) -> Result<Self> {
        if bits.take(16)? != 0x0aff {
            return Err(DecodeError::Invalid);
        }
        let small = bits.take(1)? != 0;
        let height = dimension(bits, small)?;
        let ratio = bits.take(3)? as usize;
        let width = if ratio == 0 {
            dimension(bits, small)?
        } else {
            let (numerator, denominator) =
                [(1, 1), (6, 5), (4, 3), (3, 2), (16, 9), (5, 4), (2, 1)][ratio - 1];
            if height > MAX_SIDE {
                return Err(DecodeError::Dimensions);
            }
            height * numerator / denominator
        };
        if width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS {
            return Err(DecodeError::Dimensions);
        }
        let (alpha, xyb) = if bits.take(1)? != 0 {
            (false, true)
        } else {
            bits.expect(1, 0)?; // No animation, orientation or preview extras.
            bits.expect(1, 0)?; // Integer samples.
            bits.expect(2, 0)?; // Eight bits per sample.
            bits.expect(1, 1)?; // Modular samples fit a 16-bit plane.
            let alpha = match bits.take(2)? {
                0 => false,
                1 => {
                    bits.expect(1, 1)?; // Default straight alpha channel.
                    true
                }
                _ => return Err(DecodeError::Unsupported),
            };
            let xyb = bits.take(1)? != 0;
            read_srgb(bits)?;
            bits.expect(2, 0)?; // No image extensions.
            (alpha, xyb)
        };
        bits.expect(1, 1)?; // Default transforms.
        bits.align()?;
        Ok(Self {
            width,
            height,
            alpha,
            xyb,
        })
    }
}

impl Layout {
    fn read(bits: &mut Bits<'_>, image: ImageHeader) -> Result<Self> {
        let ImageHeader {
            mut width,
            mut height,
            alpha,
            xyb,
        } = image;
        if bits.take(1)? != 0 {
            if !xyb {
                return Err(DecodeError::Unsupported);
            }
            read_toc_order(bits)?;
            return Ok(Self {
                width,
                height,
                output_width: width,
                output_height: height,
                upsampling: 1,
                xyb,
                channels: 3 + usize::from(alpha),
                group_side: 256,
                vardct: Some(FrameOptions {
                    chroma: [3, 2],
                    gaborish: true,
                    epf: 2,
                    smooth_dc: true,
                }),
                reference: None,
                patches: false,
                placement: None,
            });
        }
        let reference_only = match bits.take(2)? {
            0 => false,
            2 => true,
            _ => return Err(DecodeError::Unsupported),
        };
        let modular = bits.take(1)? != 0;
        let flags = bits.u64()?;
        const SKIP_DC_SMOOTHING: u64 = 128;
        const PATCHES: u64 = 2;
        let patches = flags & PATCHES != 0;
        if flags & !(SKIP_DC_SMOOTHING | PATCHES) != 0
            || (!modular && !xyb)
            || (reference_only && (!modular || patches))
        {
            return Err(DecodeError::Unsupported);
        }
        let smooth_dc = !modular && flags & SKIP_DC_SMOOTHING == 0;
        if !xyb {
            bits.expect(1, 0)?; // No YCbCr.
        }
        let upsampling = bits.take(2)?;
        if upsampling > 2 || ((xyb || reference_only) && upsampling != 0) {
            return Err(DecodeError::Unsupported);
        }
        if alpha {
            bits.expect(2, upsampling)?;
        }
        let upsampling = 1 << upsampling;
        let (group_side, chroma) = if modular {
            (128 << bits.take(2)?, [2, 2])
        } else {
            (256, [bits.take(3)? as u8, bits.take(3)? as u8])
        };
        if !reference_only {
            bits.expect(2, 0)?; // One pass.
        }
        let mut placement = None;
        if bits.take(1)? != 0 {
            let choices = super::CROP_FIELD;
            if !reference_only {
                if !alpha || upsampling != 1 {
                    return Err(DecodeError::Unsupported);
                }
                let x = bits.u32(choices)?;
                let y = bits.u32(choices)?;
                if x % 2 != 0 || y % 2 != 0 {
                    return Err(DecodeError::Unsupported);
                }
                placement = Some(super::Placement {
                    width,
                    height,
                    x: (x / 2) as usize,
                    y: (y / 2) as usize,
                });
            }
            width = bits.u32(choices)? as usize;
            height = bits.u32(choices)? as usize;
            if width == 0
                || height == 0
                || width > MAX_SIDE
                || height > MAX_SIDE
                || width * height > MAX_PIXELS
            {
                return Err(DecodeError::Dimensions);
            }
            if let Some(canvas) = placement {
                if canvas.x + width > canvas.width || canvas.y + height > canvas.height {
                    return Err(DecodeError::Unsupported);
                }
                if width == canvas.width && height == canvas.height {
                    placement = None;
                }
            }
        }
        let reference = if reference_only {
            let id = bits.take(2)? as usize;
            bits.expect(1, 1)?; // Save in the encoded color space.
            Some(id)
        } else {
            bits.expect(2, 0)?; // Replace blending.
            if placement.is_some() {
                bits.expect(2, 0)?;
            }
            if alpha {
                bits.expect(2, 0)?;
                if placement.is_some() {
                    bits.expect(2, 0)?;
                }
            }
            bits.expect(1, 1)?; // Last frame.
            None
        };
        bits.expect(2, 0)?; // No frame name.
        let (gaborish, epf) = read_loop_filter(bits, modular)?;
        bits.expect(2, 0)?; // No frame extensions.
        read_toc_order(bits)?;
        Ok(Self {
            width: width.div_ceil(upsampling),
            height: height.div_ceil(upsampling),
            output_width: width,
            output_height: height,
            upsampling,
            xyb,
            channels: 3 + usize::from(alpha),
            group_side,
            vardct: (!modular).then_some(FrameOptions {
                chroma,
                gaborish,
                epf,
                smooth_dc,
            }),
            reference,
            patches,
            placement,
        })
    }

    fn groups(self) -> usize {
        self.width.div_ceil(self.group_side) * self.height.div_ceil(self.group_side)
    }

    fn lf_groups(self) -> usize {
        let lf_side = 8 * self.group_side;
        self.width.div_ceil(lf_side) * self.height.div_ceil(lf_side)
    }
}

fn read_srgb(bits: &mut Bits<'_>) -> Result<()> {
    if bits.take(1)? != 0 {
        return Ok(());
    }
    bits.expect(1, 0)?; // No embedded ICC profile.
    if bits.enumeration()? != 0 || bits.enumeration()? != 1 || bits.enumeration()? != 1 {
        return Err(DecodeError::Unsupported); // RGB, D65, sRGB primaries.
    }
    bits.expect(1, 0)?; // Named transfer function.
    if bits.enumeration()? != 13 || bits.enumeration()? > 3 {
        return Err(DecodeError::Unsupported);
    }
    Ok(())
}

fn read_loop_filter(bits: &mut Bits<'_>, modular: bool) -> Result<(bool, u8)> {
    if bits.take(1)? != 0 {
        return if modular {
            Err(DecodeError::Unsupported)
        } else {
            Ok((true, 2))
        };
    }
    let gaborish = bits.take(1)? != 0;
    if gaborish {
        bits.expect(1, 0)?; // Default Gaborish weights.
    }
    let epf = bits.take(2)? as u8;
    if modular && (gaborish || epf != 0) {
        return Err(DecodeError::Unsupported);
    }
    if epf != 0 {
        bits.expect(3, 0)?; // Default EPF parameters.
    }
    bits.expect(2, 0)?; // No loop filter extensions.
    Ok((gaborish, epf))
}

fn read_toc_order(bits: &mut Bits<'_>) -> Result<()> {
    bits.expect(1, 0)?; // Natural TOC order.
    bits.align()
}

fn dimension(bits: &mut Bits<'_>, small: bool) -> Result<usize> {
    if small {
        return Ok(8 * (bits.take(5)? as usize + 1));
    }
    let selector = bits.take(2)? as usize;
    Ok(bits.take([9, 13, 18, 30][selector])? as usize + 1)
}

#[derive(Clone, Copy)]
struct Bits<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn peek(&self, width: u8) -> Result<u32> {
        let width = usize::from(width);
        if width == 0 {
            return Ok(0);
        }
        if width > 32 || self.position + width > self.bytes.len() * 8 {
            return Err(DecodeError::Truncated);
        }
        let offset = self.position / 8;
        let shift = self.position % 8;
        let tail = &self.bytes[offset..];
        let word = if let Some(data) = tail.first_chunk::<8>() {
            u64::from_le_bytes(*data)
        } else {
            let mut data = [0; 8];
            let used = (shift + width).div_ceil(8);
            data[..used].copy_from_slice(&tail[..used]);
            u64::from_le_bytes(data)
        };
        Ok(((word >> shift) & ((1u64 << width) - 1)) as u32)
    }

    fn take(&mut self, width: u8) -> Result<u32> {
        let value = self.peek(width)?;
        self.position += usize::from(width);
        Ok(value)
    }

    fn enumeration(&mut self) -> Result<u32> {
        self.u32([(0, 0), (1, 0), (2, 4), (18, 6)])
    }

    fn u32(&mut self, choices: [(u32, u8); 4]) -> Result<u32> {
        let (offset, width) = choices[self.take(2)? as usize];
        self.take(width)?
            .checked_add(offset)
            .ok_or(DecodeError::Invalid)
    }

    fn u64(&mut self) -> Result<u64> {
        match self.take(2)? {
            0 => Ok(0),
            1 => Ok(1 + u64::from(self.take(4)?)),
            2 => Ok(17 + u64::from(self.take(8)?)),
            _ => {
                let mut value = u64::from(self.take(12)?);
                for shift in (12..=60).step_by(8) {
                    if self.take(1)? == 0 {
                        break;
                    }
                    value |= u64::from(self.take(if shift == 60 { 4 } else { 8 })?) << shift;
                }
                Ok(value)
            }
        }
    }

    fn expect(&mut self, width: u8, value: u32) -> Result<()> {
        let actual = self.take(width)?;
        if actual != value {
            return Err(DecodeError::Unsupported);
        }
        Ok(())
    }

    fn align(&mut self) -> Result<()> {
        let padding = (8 - self.position % 8) % 8;
        if self.take(padding as u8)? != 0 {
            return Err(DecodeError::Invalid);
        }
        Ok(())
    }

    fn remainder(&self) -> &'a [u8] {
        &self.bytes[self.position / 8..]
    }

    fn finish(&mut self) -> Result<()> {
        self.align()?;
        if !self.remainder().is_empty() {
            return Err(DecodeError::TrailingData);
        }
        Ok(())
    }
}
