//! JPEG interchange parsing and quantized coefficient storage.

use super::{decode, transform::ZIGZAG};
use std::fmt;

pub type Block = [i16; 64];

#[derive(Clone, Copy)]
pub struct ReadLimits {
    pub max_coefficient_bytes: usize,
    pub max_scans: usize,
}

impl Default for ReadLimits {
    fn default() -> Self {
        Self {
            max_coefficient_bytes: 512 << 20,
            max_scans: 256,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ReadError {
    Invalid(&'static str),
    Unsupported(&'static str),
    ResourceLimit,
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "invalid JPEG: {reason}"),
            Self::Unsupported(reason) => write!(f, "unsupported JPEG: {reason}"),
            Self::ResourceLimit => f.write_str("JPEG exceeds the coefficient or scan limit"),
        }
    }
}
impl std::error::Error for ReadError {}

type Result<T> = std::result::Result<T, ReadError>;
pub(super) type Quantization = [u16; 64];

#[derive(Clone, Copy)]
pub struct Segment<'a> {
    pub marker: u8,
    pub data: &'a [u8],
}

/// Quantized DCT data for one component. Tables and blocks use natural 8×8 order.
pub struct Component {
    pub(super) id: u8,
    pub(super) h: usize,
    pub(super) v: usize,
    pub(super) columns: usize,
    pub(super) rows: usize,
    pub(super) stride: usize,
    pub(super) blocks: Vec<Block>,
    pub(super) ac_masks: Vec<u64>,
    table_id: usize,
    pub(super) table: Option<Quantization>,
    progression: [u8; 64],
}

impl Component {
    pub fn id(&self) -> u8 {
        self.id
    }
    pub fn sampling(&self) -> (u8, u8) {
        (self.h as u8, self.v as u8)
    }
    pub fn block_dimensions(&self) -> (usize, usize) {
        (self.columns, self.rows)
    }
    pub fn quantization(&self) -> &[u16; 64] {
        self.table.as_ref().unwrap()
    }
    /// Blocks that contribute to the image, left to right and top to bottom.
    pub fn blocks(&self) -> impl Iterator<Item = &Block> {
        self.blocks
            .chunks_exact(self.stride)
            .take(self.rows)
            .flat_map(|row| &row[..self.columns])
    }

    pub(super) fn blocks_with_ac_masks(&self) -> impl Iterator<Item = (&Block, u64)> {
        self.blocks
            .chunks_exact(self.stride)
            .zip(self.ac_masks.chunks_exact(self.stride))
            .take(self.rows)
            .flat_map(|(blocks, masks)| blocks[..self.columns].iter().zip(masks.iter().copied()))
    }
}

/// An 8-bit Huffman DCT JPEG, with its original APP/COM payloads borrowed.
pub struct Jpeg<'a> {
    pub(super) input: &'a [u8],
    pub(super) marker: u8,
    pub(super) width: u16,
    pub(super) height: u16,
    pub(super) mcu_columns: usize,
    pub(super) mcu_rows: usize,
    pub(super) components: Vec<Component>,
    pub(super) scans: Vec<Scan>,
    pub(super) metadata: Vec<Segment<'a>>,
    pub(super) rewrite_safe: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Selector {
    pub component: usize,
    pub dc: usize,
    pub ac: usize,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Scan {
    pub selectors: Vec<Selector>,
    pub first: usize,
    pub last: usize,
    pub high: u8,
    pub low: u8,
}

impl Scan {
    pub fn ac_band(&self) -> u64 {
        (u64::MAX << self.first) & (u64::MAX >> (63 - self.last))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub columns: usize,
    pub rows: usize,
    pub interleaved: bool,
}

impl Grid {
    pub fn blocks(self, component: &Component, unit: usize) -> impl Iterator<Item = usize> {
        let (x, y) = (unit % self.columns, unit / self.columns);
        let (h, v) = if self.interleaved {
            (component.h, component.v)
        } else {
            (1, 1)
        };
        let first = y * v * component.stride + x * h;
        let stride = component.stride;
        (0..v).flat_map(move |row| (first + row * stride)..(first + row * stride + h))
    }
}

impl<'a> Jpeg<'a> {
    pub fn read(input: &'a [u8], limits: ReadLimits) -> Result<Self> {
        Self::read_picture(input, limits, None, usize::MAX)
    }

    /// Parses a JPEG with a bound on its raster as well as its coefficient storage.
    pub fn read_for_pixels(input: &'a [u8], max_pixels: usize) -> Result<Self> {
        Self::read_picture(input, ReadLimits::default(), None, max_pixels)
    }

    /// Checks a recode against this frame without allocating another coefficient plane.
    /// Each scan is decoded and checked at its own successive approximation.
    pub fn verify_recompression(&self, input: &[u8], limits: ReadLimits) -> Result<()> {
        Jpeg::read_picture(input, limits, Some(self), usize::MAX).map(|_| ())
    }

    fn read_picture(
        input: &'a [u8],
        limits: ReadLimits,
        reference: Option<&Jpeg<'_>>,
        max_pixels: usize,
    ) -> Result<Self> {
        if !input.starts_with(&[0xff, 0xd8]) {
            return Err(ReadError::Invalid("missing SOI"));
        }
        let mut frame: Option<Self> = None;
        let mut metadata = Vec::new();
        let mut rewrite_safe = true;
        let mut quantization = [None; 4];
        let mut huffman: [Option<decode::Huffman>; 8] = std::array::from_fn(|_| None);
        let mut restart = 0;
        let mut scans = 0;
        let mut at = 2;
        loop {
            let marker = next_marker(input, &mut at)?;
            if marker == 0xd9 {
                break;
            }
            if matches!(marker, 0x01 | 0xd0..=0xd8 | 0x00) {
                return Err(ReadError::Invalid("unexpected standalone marker"));
            }
            let length = u16::from_be_bytes(take(input, &mut at, 2)?.try_into().unwrap()) as usize;
            let payload = take(
                input,
                &mut at,
                length
                    .checked_sub(2)
                    .ok_or(ReadError::Invalid("segment length"))?,
            )?;
            match marker {
                0xc0..=0xc2 if frame.is_none() => {
                    let parsed = Self::frame(
                        input,
                        marker,
                        payload,
                        limits,
                        reference.is_none(),
                        max_pixels,
                    )?;
                    if reference.is_some_and(|source| !source.same_frame(&parsed)) {
                        return Err(ReadError::Invalid("recompressed frame differs"));
                    }
                    frame = Some(parsed);
                }
                0xc0..=0xcf if !matches!(marker, 0xc4 | 0xc8 | 0xcc) => {
                    return Err(ReadError::Unsupported(
                        "frame coding mode or multiple frames",
                    ));
                }
                0xdb => read_quantization(payload, &mut quantization)?,
                0xc4 => read_huffman(payload, &mut huffman)?,
                0xdd => {
                    restart = u16::from_be_bytes(
                        payload
                            .try_into()
                            .map_err(|_| ReadError::Invalid("DRI length"))?,
                    ) as usize;
                }
                0xda => {
                    scans += 1;
                    if scans > limits.max_scans {
                        return Err(ReadError::ResourceLimit);
                    }
                    let frame = frame
                        .as_mut()
                        .ok_or(ReadError::Invalid("scan before frame"))?;
                    let scan = frame.read_scan(payload, &quantization)?;
                    if let Some(source) = reference {
                        at = decode::verify_scan(input, at, source, &scan, &huffman, restart)?;
                    } else {
                        at = decode::scan(input, at, frame, &scan, &huffman, restart)?;
                        frame.scans.push(scan);
                    }
                }
                0xe0..=0xef | 0xfe => {
                    // MPF carries offsets. APP11 may authenticate the image (JUMBF/C2PA).
                    rewrite_safe &= !(marker == 0xe2 && payload.starts_with(b"MPF\0"))
                        && marker != 0xeb
                        && (scans == 0 || marker == 0xfe);
                    metadata.push(Segment {
                        marker,
                        data: payload,
                    });
                }
                _ => {
                    return Err(ReadError::Unsupported(
                        "marker outside 8-bit Huffman DCT JPEG",
                    ))
                }
            }
        }
        let mut frame = frame.ok_or(ReadError::Invalid("missing frame"))?;
        if scans == 0 || frame.components.iter().any(|c| c.progression[0] == u8::MAX) {
            return Err(ReadError::Invalid("missing component scan"));
        }
        frame.metadata = metadata;
        frame.rewrite_safe = rewrite_safe && at == input.len();
        if let Some(source) = reference {
            if !frame.rewrite_safe || !source.same_metadata(&frame) {
                return Err(ReadError::Invalid(
                    "recompressed metadata or file boundary differs",
                ));
            }
            for (component, expected) in frame.components.iter().zip(&source.components) {
                if component.table != expected.table {
                    return Err(ReadError::Invalid("recompressed quantization differs"));
                }
                verify_remaining_planes(component, expected)?;
            }
        }
        Ok(frame)
    }

    pub fn dimensions(&self) -> (u16, u16) {
        (self.width, self.height)
    }
    pub fn is_progressive(&self) -> bool {
        self.marker == 0xc2
    }
    pub fn components(&self) -> &[Component] {
        &self.components
    }
    pub fn metadata(&self) -> &[Segment<'a>] {
        &self.metadata
    }

    /// Whether the two frames retain the same stored picture and APP/COM payloads.
    pub fn same_quantized_picture(&self, other: &Self) -> bool {
        self.same_quantized_samples(other) && self.same_metadata(other)
    }

    /// Verifies all encoded color components without interpreting an ICC profile.
    pub fn same_quantized_samples(&self, other: &Self) -> bool {
        self.same_frame(other)
            && self.components.iter().zip(&other.components).all(|(a, b)| {
                a.quantization() == b.quantization() && a.blocks().eq(b.blocks())
            })
    }

    fn same_frame(&self, other: &Jpeg<'_>) -> bool {
        self.marker == other.marker
            && self.dimensions() == other.dimensions()
            && self.components.len() == other.components.len()
            && self
                .components
                .iter()
                .zip(&other.components)
                .all(|(a, b)| a.id() == b.id() && a.sampling() == b.sampling())
    }

    fn same_metadata(&self, other: &Jpeg<'_>) -> bool {
        self.metadata
            .iter()
            .map(|s| (s.marker, s.data))
            .eq(other.metadata.iter().map(|s| (s.marker, s.data)))
    }

    pub(super) fn grid(&self, scan: &Scan) -> Grid {
        if scan.selectors.len() > 1 {
            Grid {
                columns: self.mcu_columns,
                rows: self.mcu_rows,
                interleaved: true,
            }
        } else {
            let c = &self.components[scan.selectors[0].component];
            Grid {
                columns: c.columns,
                rows: c.rows,
                interleaved: false,
            }
        }
    }

    pub(super) fn frame(
        input: &'a [u8],
        marker: u8,
        payload: &[u8],
        limits: ReadLimits,
        store_coefficients: bool,
        max_pixels: usize,
    ) -> Result<Self> {
        let &[precision, y0, y1, x0, x1, count, ref records @ ..] = payload else {
            return Err(ReadError::Invalid("short frame"));
        };
        if precision != 8 {
            return Err(ReadError::Unsupported("sample precision"));
        }
        let (width, height) = (u16::from_be_bytes([x0, x1]), u16::from_be_bytes([y0, y1]));
        if height == 0 {
            return Err(ReadError::Unsupported("height supplied by DNL"));
        }
        if count == 0 || width == 0 || records.len() != usize::from(count) * 3 {
            return Err(ReadError::Invalid("frame dimensions or components"));
        }
        if usize::from(width) * usize::from(height) > max_pixels {
            return Err(ReadError::ResourceLimit);
        }
        if count > 4 {
            return Err(ReadError::Unsupported("more than four components"));
        }
        let mut ids = [false; 256];
        let mut specs = Vec::new();
        for r in records.chunks_exact(3) {
            let (h, v) = ((r[1] >> 4) as usize, (r[1] & 15) as usize);
            if !(1..=4).contains(&h)
                || !(1..=4).contains(&v)
                || r[2] > 3
                || std::mem::replace(&mut ids[r[0] as usize], true)
            {
                return Err(ReadError::Invalid("component sampling or identifier"));
            }
            specs.push((r[0], h, v, r[2] as usize));
        }
        let max_h = specs.iter().map(|r| r.1).max().unwrap();
        let max_v = specs.iter().map(|r| r.2).max().unwrap();
        let mcu_columns = usize::from(width).div_ceil(max_h * 8);
        let mcu_rows = usize::from(height).div_ceil(max_v * 8);
        let blocks = mcu_columns
            .checked_mul(mcu_rows)
            .and_then(|n| n.checked_mul(specs.iter().map(|s| s.1 * s.2).sum()))
            .ok_or(ReadError::ResourceLimit)?;
        if blocks
            > limits.max_coefficient_bytes.min(isize::MAX as usize) / std::mem::size_of::<Block>()
        {
            return Err(ReadError::ResourceLimit);
        }
        let mut components = Vec::new();
        for (id, h, v, table_id) in specs {
            let stride = mcu_columns * h;
            let count = stride * mcu_rows * v;
            let mut blocks = Vec::new();
            let mut ac_masks = Vec::new();
            if store_coefficients {
                blocks
                    .try_reserve_exact(count)
                    .map_err(|_| ReadError::ResourceLimit)?;
                blocks.resize(count, [0; 64]);
                if marker == 0xc2 {
                    ac_masks
                        .try_reserve_exact(count)
                        .map_err(|_| ReadError::ResourceLimit)?;
                    ac_masks.resize(count, 0);
                }
            }
            components.push(Component {
                id,
                h,
                v,
                columns: (usize::from(width) * h).div_ceil(max_h * 8),
                rows: (usize::from(height) * v).div_ceil(max_v * 8),
                stride,
                blocks,
                ac_masks,
                table_id,
                table: None,
                progression: [u8::MAX; 64],
            });
        }
        Ok(Self {
            input,
            marker,
            width,
            height,
            mcu_columns,
            mcu_rows,
            components,
            scans: Vec::new(),
            metadata: Vec::new(),
            rewrite_safe: false,
        })
    }

    fn read_scan(&mut self, data: &[u8], quantization: &[Option<Quantization>; 4]) -> Result<Scan> {
        let count = *data.first().ok_or(ReadError::Invalid("empty SOS"))? as usize;
        if count == 0 || count > self.components.len() || data.len() != 4 + 2 * count {
            return Err(ReadError::Invalid("scan component count"));
        }
        let (first, last) = (data[1 + 2 * count] as usize, data[2 + 2 * count] as usize);
        let (high, low) = (data[3 + 2 * count] >> 4, data[3 + 2 * count] & 15);
        if self.is_progressive() {
            if first > last
                || last > 63
                || (first == 0 && last != 0)
                || (first != 0 && count != 1)
                || low > 13
                || high > 13
                || (high != 0 && high != low + 1)
            {
                return Err(ReadError::Invalid("progressive scan parameters"));
            }
        } else if (first, last, high, low) != (0, 63, 0, 0) {
            return Err(ReadError::Invalid("sequential scan parameters"));
        }
        let mut selectors = Vec::<Selector>::new();
        let mut units = 0;
        for r in data[1..1 + 2 * count].chunks_exact(2) {
            let component = self
                .components
                .iter()
                .position(|c| c.id == r[0])
                .ok_or(ReadError::Invalid("unknown scan component"))?;
            if selectors.iter().any(|s| s.component == component) {
                return Err(ReadError::Invalid("duplicate scan component"));
            }
            let (dc, ac) = ((r[1] >> 4) as usize, (r[1] & 15) as usize);
            let limit = if self.marker == 0xc0 { 2 } else { 4 };
            if dc >= limit || ac >= limit {
                return Err(ReadError::Invalid("Huffman selector"));
            }
            let c = &mut self.components[component];
            units += c.h * c.v;
            let table =
                quantization[c.table_id].ok_or(ReadError::Invalid("missing quantization table"))?;
            if self.marker == 0xc0 && table.iter().any(|&q| q > 255) {
                return Err(ReadError::Invalid("baseline quantization precision"));
            }
            // A component's quantization table is latched on its first scan.
            c.table.get_or_insert(table);
            if first != 0 && c.progression[0] == u8::MAX {
                return Err(ReadError::Invalid("AC before DC"));
            }
            for bits in &mut c.progression[first..=last] {
                if (high == 0 && *bits != u8::MAX) || (high != 0 && *bits != high) {
                    return Err(ReadError::Invalid("successive approximation order"));
                }
                *bits = low;
            }
            selectors.push(Selector {
                component,
                dc,
                ac: ac + 4,
            });
        }
        if count > 1 && units > 10 {
            return Err(ReadError::Invalid("too many blocks per interleaved MCU"));
        }
        Ok(Scan {
            selectors,
            first,
            last,
            high,
            low,
        })
    }
}

fn verify_remaining_planes(component: &Component, expected: &Component) -> Result<()> {
    let incomplete = component
        .progression
        .iter()
        .enumerate()
        .fold(0u64, |mask, (k, &low)| mask | (u64::from(low != 0) << k));
    if incomplete == 0 {
        return Ok(());
    }
    // An omitted band decodes as zero. An unfinished band must have zero
    // bits below its last approximation, including the DC bit planes.
    for (block, mask) in expected.blocks_with_ac_masks() {
        let mut check = incomplete & (mask | 1);
        while check != 0 {
            let k = check.trailing_zeros() as usize;
            check &= check - 1;
            let low = component.progression[k].min(16);
            let untransmitted = u16::MAX >> (16 - low);
            if block[ZIGZAG[k]].unsigned_abs() & untransmitted != 0 {
                return Err(ReadError::Invalid(
                    "recompressed scan omitted coefficient bits",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn next_marker(input: &[u8], at: &mut usize) -> Result<u8> {
    if take(input, at, 1)?[0] != 0xff {
        return Err(ReadError::Invalid("marker prefix"));
    }
    loop {
        let marker = take(input, at, 1)?[0];
        if marker != 0xff {
            return Ok(marker);
        }
    }
}

fn take<'a>(data: &'a [u8], at: &mut usize, count: usize) -> Result<&'a [u8]> {
    let rest = data
        .get(*at..)
        .and_then(|d| d.get(..count))
        .ok_or(ReadError::Invalid("truncated segment"))?;
    *at += count;
    Ok(rest)
}

fn read_quantization(data: &[u8], tables: &mut [Option<Quantization>; 4]) -> Result<()> {
    let mut at = 0;
    if data.is_empty() {
        return Err(ReadError::Invalid("empty DQT"));
    }
    while at < data.len() {
        let header = take(data, &mut at, 1)?[0];
        if header & 15 > 3 || header >> 4 > 1 {
            return Err(ReadError::Invalid("quantization selector"));
        }
        let mut values = [0; 64];
        for k in ZIGZAG {
            let q = if header >> 4 == 0 {
                u16::from(take(data, &mut at, 1)?[0])
            } else {
                u16::from_be_bytes(take(data, &mut at, 2)?.try_into().unwrap())
            };
            if q == 0 {
                return Err(ReadError::Invalid("zero quantizer"));
            }
            values[k] = q;
        }
        tables[(header & 15) as usize] = Some(values);
    }
    Ok(())
}

fn read_huffman(data: &[u8], tables: &mut [Option<decode::Huffman>; 8]) -> Result<()> {
    let mut at = 0;
    if data.is_empty() {
        return Err(ReadError::Invalid("empty DHT"));
    }
    while at < data.len() {
        let header = take(data, &mut at, 1)?[0];
        if header & 15 > 3 || header >> 4 > 1 {
            return Err(ReadError::Invalid("Huffman table selector"));
        }
        let counts: &[u8; 16] = take(data, &mut at, 16)?.try_into().unwrap();
        let symbols = take(data, &mut at, counts.iter().map(|&n| n as usize).sum())?;
        tables[((header >> 4) * 4 + (header & 15)) as usize] =
            Some(decode::Huffman::new(counts, symbols)?);
    }
    Ok(())
}
