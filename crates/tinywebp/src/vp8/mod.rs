//! Reconstruction of WebP VP8 keyframes according to RFC 6386.

pub(super) mod encode;
mod filter;
mod pixels;
mod tables;

pub(super) use encode::repack::recompress as recompress_entropy;
use filter::{Filter, MacroblockFilter};
use pixels::{inverse, walsh, Plane, Yuv};

use super::{riff, MAX_PIXELS};
use tables::{AC_QUANT, B_MODES, COEFF_DEFAULT, COEFF_UPDATE, DC_QUANT};

const DC: u8 = 0;
const TRUE_MOTION: u8 = 1;
const VERTICAL: u8 = 2;
const HORIZONTAL: u8 = 3;
const DOWN_LEFT: u8 = 4;
const DOWN_RIGHT: u8 = 5;
const VERTICAL_RIGHT: u8 = 6;
const VERTICAL_LEFT: u8 = 7;
const HORIZONTAL_DOWN: u8 = 8;
const HORIZONTAL_UP: u8 = 9;
const COEFF_TYPE_SIZE: usize = 8 * 3 * 11;
const INTRA_TREE: [i8; 18] = [
    0, 2, -1, 4, -2, 6, 8, 12, -3, 10, -5, -6, -4, 14, -7, 16, -8, -9,
];
const BAND: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const CATEGORY_PROBS: [&[u8]; 6] = [
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];

struct BoolReader<'a> {
    bytes: &'a [u8],
    offset: usize,
    range: u32,
    code: u32,
}

impl<'a> BoolReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let prefix = [
            bytes.first().copied().unwrap_or(0),
            bytes.get(1).copied().unwrap_or(0),
        ];
        Self {
            bytes,
            offset: 16,
            range: 255,
            code: u32::from(u16::from_be_bytes(prefix)),
        }
    }

    fn bits(&mut self, count: usize) -> u32 {
        if count == 0 {
            return 0;
        }
        let start = self.offset / 8;
        let end = self.offset % 8 + count;
        self.offset += count;
        let byte = |at| u32::from(self.bytes.get(at).copied().unwrap_or(0));
        let value = if end <= 8 {
            byte(start) >> (8 - end)
        } else {
            (byte(start) << (end - 8)) | (byte(start + 1) >> (16 - end))
        };
        value & ((1 << count) - 1)
    }

    fn flag(&mut self, probability: u8) -> bool {
        let split = 1 + (((self.range - 1) * u32::from(probability)) >> 8);
        let value = self.code >= split << 8;
        if value {
            self.range -= split;
            self.code -= split << 8;
        } else {
            self.range = split;
        }
        let shift = (self.range as u8).leading_zeros();
        self.range <<= shift;
        self.code = (self.code << shift) | self.bits(shift as usize);
        value
    }

    fn valid(&self) -> bool {
        // The boolean decoder reads ahead, with at most one zero byte of padding.
        self.bytes.first().is_some_and(|&byte| byte < 255)
            && self.offset <= self.bytes.len().saturating_mul(8).saturating_add(8)
    }
}

#[derive(Clone, Copy)]
enum HeaderPhase {
    PartitionCount,
    TokenProbabilities,
    SkipProbability,
}

trait ReadFlags {
    fn flag(&mut self, probability: u8) -> bool;

    fn valid(&self) -> bool;

    fn coefficient(&mut self, probability: u8, _index: usize) -> bool {
        self.flag(probability)
    }

    fn header_phase(&mut self, _phase: HeaderPhase) {}

    fn literal(&mut self, count: usize) -> i32 {
        (0..count).fold(0, |v, _| 2 * v + i32::from(self.flag(128)))
    }

    fn with_sign(&mut self, value: i32) -> i32 {
        if self.flag(128) {
            -value
        } else {
            value
        }
    }

    fn delta(&mut self, count: usize) -> i32 {
        if self.flag(128) {
            let value = self.literal(count);
            self.with_sign(value)
        } else {
            0
        }
    }

    fn subblock_mode(&mut self, above: u8, left: u8) -> u8 {
        let probs = 9 * (10 * usize::from(above) + usize::from(left));
        let mut node = 0;
        loop {
            let next = INTRA_TREE[node + usize::from(self.flag(B_MODES[probs + node / 2]))];
            if next <= 0 {
                return (-next) as u8;
            }
            node = next as usize;
        }
    }

    fn luma_mode(&mut self) -> Option<u8> {
        if !self.flag(145) {
            None
        } else if self.flag(156) {
            Some(if self.flag(128) {
                TRUE_MOTION
            } else {
                HORIZONTAL
            })
        } else {
            Some(if self.flag(163) { VERTICAL } else { DC })
        }
    }

    fn chroma_mode(&mut self) -> u8 {
        if !self.flag(142) {
            DC
        } else if !self.flag(114) {
            VERTICAL
        } else if self.flag(183) {
            TRUE_MOTION
        } else {
            HORIZONTAL
        }
    }

    fn magnitude(&mut self, p: &[u8], base: usize) -> i32 {
        if !self.coefficient(p[2], base + 2) {
            return 1;
        }
        if !self.coefficient(p[3], base + 3) {
            return if self.coefficient(p[4], base + 4) {
                3 + i32::from(self.coefficient(p[5], base + 5))
            } else {
                2
            };
        }
        let category = if !self.coefficient(p[6], base + 6) {
            usize::from(self.coefficient(p[7], base + 7))
        } else {
            let high = usize::from(self.coefficient(p[8], base + 8));
            2 + 2 * high + usize::from(self.coefficient(p[9 + high], base + 9 + high))
        };
        let extra = CATEGORY_PROBS[category]
            .iter()
            .fold(0, |n, &p| 2 * n + i32::from(self.flag(p)));
        (3 + (2 << category)) + extra
    }
}

impl ReadFlags for BoolReader<'_> {
    fn flag(&mut self, probability: u8) -> bool {
        BoolReader::flag(self, probability)
    }

    fn valid(&self) -> bool {
        BoolReader::valid(self)
    }
}

#[derive(Clone, Copy)]
struct Quant {
    y: [i32; 2],
    y_dc: [i32; 2],
    uv: [i32; 2],
}

impl Quant {
    fn new(base: i32, [y_dc, y2_dc, y2_ac, uv_dc, uv_ac]: [i32; 5]) -> Self {
        let dc = |delta: i32| DC_QUANT[(base + delta).clamp(0, 127) as usize];
        let ac = |delta: i32| AC_QUANT[(base + delta).clamp(0, 127) as usize];
        Self {
            y: [dc(y_dc), ac(0)],
            y_dc: [2 * dc(y2_dc), (ac(y2_ac) * 155 / 100).max(8)],
            uv: [dc(uv_dc).min(132), ac(uv_ac)],
        }
    }
}

struct Header {
    segment_map: Option<[u8; 3]>,
    quant: [Quant; 4],
    coeff: [u8; 4 * COEFF_TYPE_SIZE],
    skip: Option<u8>,
    partitions: usize,
    filter: Filter,
}

impl Header {
    fn read(flags: &mut impl ReadFlags) -> Option<Self> {
        if flags.flag(128) {
            return None; // Reserved color space.
        }
        flags.flag(128); // Pixel clipping type.
        let segmented = flags.flag(128);
        let mapped = segmented && flags.flag(128);
        let mut absolute = segmented;
        let mut quant_offset = [0; 4];
        let mut filter_offset = [0; 4];
        if segmented && flags.flag(128) {
            absolute = flags.flag(128);
            quant_offset = std::array::from_fn(|_| flags.delta(7));
            filter_offset = std::array::from_fn(|_| flags.delta(6));
        }
        let segment_map = mapped.then(|| {
            std::array::from_fn(|_| {
                if flags.flag(128) {
                    flags.literal(8) as u8
                } else {
                    255
                }
            })
        });
        let simple = flags.flag(128);
        let level = flags.literal(6);
        let sharpness = flags.literal(3);
        let mut reference_delta = 0;
        let mut b_mode_delta = 0;
        if flags.flag(128) && flags.flag(128) {
            let refs: [i32; 4] = std::array::from_fn(|_| flags.delta(6));
            let modes: [i32; 4] = std::array::from_fn(|_| flags.delta(6));
            reference_delta = refs[0];
            b_mode_delta = modes[0];
        }
        let filter = Filter {
            enabled: level > 0,
            simple,
            sharpness,
            levels: filter_offset.map(|offset| if absolute { offset } else { level + offset }),
            reference_delta,
            b_mode_delta,
        };
        flags.header_phase(HeaderPhase::PartitionCount);
        let partitions = 1 << flags.literal(2);
        let quant_base = flags.literal(7);
        let quant_delta = std::array::from_fn(|_| flags.delta(4));
        let quant = quant_offset.map(|offset| {
            Quant::new(
                if absolute {
                    offset
                } else {
                    quant_base + offset
                },
                quant_delta,
            )
        });
        flags.flag(128); // Entropy refresh only affects subsequent frames.
        flags.header_phase(HeaderPhase::TokenProbabilities);
        let mut coeff = COEFF_DEFAULT;
        for (p, update) in coeff.iter_mut().zip(COEFF_UPDATE) {
            if flags.flag(update) {
                *p = flags.literal(8) as u8;
            }
        }
        flags.header_phase(HeaderPhase::SkipProbability);
        let skip = flags.flag(128).then(|| flags.literal(8) as u8);
        flags.valid().then_some(Self {
            segment_map,
            quant,
            coeff,
            skip,
            partitions,
            filter,
        })
    }

    fn block(
        &self,
        flags: &mut impl ReadFlags,
        top: &mut Context,
        left: &mut Context,
    ) -> Macroblock {
        let segment = self.segment_map.map_or(0, |p| {
            let branch = usize::from(flags.flag(p[0]));
            2 * branch + usize::from(flags.flag(p[1 + branch]))
        });
        let skip = self.skip.is_some_and(|p| flags.flag(p));
        let luma = flags.luma_mode();
        let mut subblocks = [0; 16];
        if let Some(mode) = luma {
            top.modes = [mode; 4];
            left.modes = [mode; 4];
        } else {
            for (row, left_mode) in subblocks.chunks_exact_mut(4).zip(&mut left.modes) {
                for (value, above) in row.iter_mut().zip(&mut top.modes) {
                    *value = flags.subblock_mode(*above, *left_mode);
                    *above = *value;
                    *left_mode = *value;
                }
            }
        }
        Macroblock {
            segment,
            skip,
            luma,
            subblocks,
            chroma: flags.chroma_mode(),
        }
    }
}

struct Macroblock {
    segment: usize,
    skip: bool,
    luma: Option<u8>,
    subblocks: [u8; 16],
    chroma: u8,
}

#[derive(Default)]
struct Context {
    modes: [u8; 4],
    nz: [bool; 8],
    y_dc: bool,
}

fn read_coeff(
    source: &mut impl ReadFlags,
    table: &[u8; 4 * COEFF_TYPE_SIZE],
    plane: usize,
    quant: [i32; 2],
    first: usize,
    mut context: usize,
    output: &mut [i32; 16],
) -> bool {
    let mut nonzero = false;
    let mut check_end = true;
    for i in first..16 {
        let offset = plane * COEFF_TYPE_SIZE + 11 * (3 * BAND[i] + context);
        let p = &table[offset..][..11];
        if check_end && !source.coefficient(p[0], offset) {
            break;
        }
        check_end = source.coefficient(p[1], offset + 1);
        if check_end {
            let value = source.magnitude(p, offset);
            output[ZIGZAG[i]] =
                i32::from((source.with_sign(value) * quant[usize::from(i > 0)]) as i16);
            context = if value == 1 { 1 } else { 2 };
            nonzero = true;
        } else {
            context = 0;
        }
    }
    nonzero
}

fn read_macroblock(
    mb: &Macroblock,
    source: &mut impl ReadFlags,
    h: &Header,
    above: &mut Context,
    left: &mut Context,
    output: &mut [[i32; 16]; 24],
) -> bool {
    if mb.skip {
        above.nz.fill(false);
        left.nz.fill(false);
        if mb.luma.is_some() {
            above.y_dc = false;
            left.y_dc = false;
        }
        return false;
    }
    let quant = h.quant[mb.segment];
    let luma16 = mb.luma.is_some();
    if luma16 {
        let mut dc = [0; 16];
        let ctx = usize::from(above.y_dc) + usize::from(left.y_dc);
        let nz = read_coeff(source, &h.coeff, 1, quant.y_dc, 0, ctx, &mut dc);
        above.y_dc = nz;
        left.y_dc = nz;
        if nz {
            let dc = inverse(dc, walsh, 3);
            for (block, value) in output.iter_mut().zip(dc) {
                block[0] = value;
            }
        }
    }
    let luma_type = if luma16 { 0 } else { 3 };
    let mut offset = 0;
    let mut any = false;
    for (begin, side, kind, quant, first) in [
        (0, 4, luma_type, quant.y, usize::from(luma16)),
        (4, 2, 2, quant.uv, 0),
        (6, 2, 2, quant.uv, 0),
    ] {
        for row in 0..side {
            for col in 0..side {
                let top_nz = &mut above.nz[begin + col];
                let left_nz = &mut left.nz[begin + row];
                let ctx = usize::from(*top_nz) + usize::from(*left_nz);
                let block = &mut output[offset];
                let nz = read_coeff(source, &h.coeff, kind, quant, first, ctx, block);
                *top_nz = nz;
                *left_nz = nz;
                any |= nz || block[0] != 0;
                offset += 1;
            }
        }
    }
    any
}

fn read_partitions(mut data: &[u8], count: usize) -> Option<Vec<BoolReader<'_>>> {
    let (lengths, remaining) = data.split_at_checked(3 * (count - 1))?;
    data = remaining;
    let mut readers = Vec::with_capacity(count);
    for length in lengths.chunks_exact(3) {
        let len = riff::read_u24(*length.first_chunk()?) as usize;
        let (part, rest) = data.split_at_checked(len)?;
        readers.push(BoolReader::new(part));
        data = rest;
    }
    readers.push(BoolReader::new(data));
    Some(readers)
}

pub(super) fn read(data: &[u8]) -> Option<Yuv> {
    let (width, height) = riff::vp8_dimensions(data)?;
    let tag = riff::read_u24(*data.first_chunk()?) as usize;
    if width * height > MAX_PIXELS || tag & 0x10 == 0 || (tag >> 1) & 7 > 3 {
        return None;
    }
    let (first, tail) = data[10..].split_at_checked(tag >> 5)?;
    let mut flags = BoolReader::new(first);
    let header = Header::read(&mut flags)?;
    let mut partitions = read_partitions(tail, header.partitions)?;
    let cols = width.div_ceil(16);
    let rows = height.div_ceil(16);
    let mut frame = Yuv {
        width,
        height,
        y: Plane::new(16 * cols, 16 * rows)?,
        u: Plane::new(8 * cols, 8 * rows)?,
        v: Plane::new(8 * cols, 8 * rows)?,
    };
    let mut above: Vec<_> = (0..cols).map(|_| Context::default()).collect();
    let mut filters = Vec::new();
    if header.filter.enabled {
        filters.try_reserve_exact(cols * rows).ok()?;
    }
    for row in 0..rows {
        let mut left = Context::default();
        let source = &mut partitions[row % header.partitions];
        for (col, above) in above.iter_mut().enumerate() {
            let mb = header.block(&mut flags, above, &mut left);
            let mut coeff = [[0; 16]; 24];
            let has_residual = read_macroblock(&mb, source, &header, above, &mut left, &mut coeff);
            if !flags.valid() || !source.valid() {
                return None;
            }
            let (x, y) = (col * 16, row * 16);
            if let Some(mode) = mb.luma {
                frame.y.pred_large(x, y, 16, mode);
            }
            for (i, (block, mode)) in coeff[..16].iter().zip(mb.subblocks).enumerate() {
                let (x, y) = (x + 4 * (i % 4), y + 4 * (i / 4));
                if mb.luma.is_none() {
                    frame.y.pred_small(x, y, mode);
                }
                frame.y.add(x, y, *block);
            }
            let (x, y) = (x / 2, y / 2);
            for (plane, coeff) in [&mut frame.u, &mut frame.v]
                .into_iter()
                .zip(coeff[16..].chunks_exact(4))
            {
                plane.pred_large(x, y, 8, mb.chroma);
                for (i, block) in coeff.iter().enumerate() {
                    plane.add(x + 4 * (i % 2), y + 4 * (i / 2), *block);
                }
            }
            if header.filter.enabled {
                filters.push(MacroblockFilter {
                    segment: mb.segment,
                    small_luma: mb.luma.is_none(),
                    has_residual,
                });
            }
        }
    }
    header.filter.apply(&mut frame, cols, &filters);
    Some(frame)
}
