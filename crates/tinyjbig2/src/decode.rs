//! A JBIG2 decoder (ITU-T T.88) for the embedded streams `jbig2.rs` writes, kept apart from the
//! encoder so that it can check it: it is written from the standard's decoding procedures (the
//! arithmetic decoder of Annex E.3, and the generic region decoding procedure of 6.2 with every
//! template pixel read one by one at the position the standard gives it) and shares no code
//! with the encoder, which slides windows over the rows instead.
//!
//! It reads one page information segment and one immediate generic region segment that covers
//! the page, with arithmetic coding under template 0, any adaptive pixel positions and typical
//! prediction, and refuses everything else.

/// Table E.1 of the standard: `Qe`, the next state after a more probable symbol (NMPS) and after
/// a less probable one (NLPS), and SWITCH.
const QE: [(u32, u8, u8, u8); 47] = [
    (0x5601, 1, 1, 1),
    (0x3401, 2, 6, 0),
    (0x1801, 3, 9, 0),
    (0x0AC1, 4, 12, 0),
    (0x0521, 5, 29, 0),
    (0x0221, 38, 33, 0),
    (0x5601, 7, 6, 1),
    (0x5401, 8, 14, 0),
    (0x4801, 9, 14, 0),
    (0x3801, 10, 14, 0),
    (0x3001, 11, 17, 0),
    (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0),
    (0x1601, 29, 21, 0),
    (0x5601, 15, 14, 1),
    (0x5401, 16, 14, 0),
    (0x5101, 17, 15, 0),
    (0x4801, 18, 16, 0),
    (0x3801, 19, 17, 0),
    (0x3401, 20, 18, 0),
    (0x3001, 21, 19, 0),
    (0x2801, 22, 19, 0),
    (0x2401, 23, 20, 0),
    (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0),
    (0x1801, 26, 23, 0),
    (0x1601, 27, 24, 0),
    (0x1401, 28, 25, 0),
    (0x1201, 29, 26, 0),
    (0x1101, 30, 27, 0),
    (0x0AC1, 31, 28, 0),
    (0x09C1, 32, 29, 0),
    (0x08A1, 33, 30, 0),
    (0x0521, 34, 31, 0),
    (0x0441, 35, 32, 0),
    (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0),
    (0x0141, 38, 35, 0),
    (0x0111, 39, 36, 0),
    (0x0085, 40, 37, 0),
    (0x0049, 41, 38, 0),
    (0x0025, 42, 39, 0),
    (0x0015, 43, 40, 0),
    (0x0009, 44, 41, 0),
    (0x0005, 45, 42, 0),
    (0x0001, 45, 43, 0),
    (0x5601, 46, 46, 0),
];

/// The statistics of one context: its row in the table and the meaning of the more probable
/// symbol.
#[derive(Clone, Copy, Default)]
pub struct Statistics {
    index: u8,
    mps: u8,
}

/// The arithmetic decoder (T.88 Annex E.3): registers `C` (32 bits, `Chigh` on top), `A`, the
/// shift counter `CT`, and the byte pointer `BP`.
pub struct MqDecoder<'a> {
    data: &'a [u8],
    bp: usize,
    c: u32,
    a: u32,
    ct: u32,
}

impl<'a> MqDecoder<'a> {
    /// INITDEC.
    pub fn new(data: &'a [u8]) -> Self {
        let mut decoder = Self {
            data,
            bp: 0,
            c: 0,
            a: 0,
            ct: 0,
        };
        decoder.c = u32::from(decoder.byte(0)) << 16;
        decoder.byte_in();
        decoder.c <<= 7;
        decoder.ct -= 7;
        decoder.a = 0x8000;
        decoder
    }

    /// The byte at `index`; the data ends in a marker, and reading past it gives 0xFF, which
    /// BYTEIN treats as one.
    fn byte(&self, index: usize) -> u8 {
        self.data.get(index).copied().unwrap_or(0xFF)
    }

    /// BYTEIN.
    fn byte_in(&mut self) {
        if self.byte(self.bp) == 0xFF {
            let next = self.byte(self.bp + 1);
            if next > 0x8F {
                self.c = self.c.wrapping_add(0xFF00);
                self.ct = 8;
            } else {
                self.bp += 1;
                self.c = self.c.wrapping_add(u32::from(next) << 9);
                self.ct = 7;
            }
        } else {
            self.bp += 1;
            self.c = self.c.wrapping_add(u32::from(self.byte(self.bp)) << 8);
            self.ct = 8;
        }
    }

    /// RENORMD.
    fn renormalize(&mut self) {
        loop {
            if self.ct == 0 {
                self.byte_in();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.a & 0x8000 != 0 {
                break;
            }
        }
    }

    /// DECODE: the next decision, in the context whose statistics are `cx`.
    pub fn decode(&mut self, cx: &mut Statistics) -> u8 {
        let (qe, next_mps, next_lps, switch) = QE[usize::from(cx.index)];
        self.a -= qe;
        let decision;
        if (self.c >> 16) < qe {
            // LPS_EXCHANGE
            if self.a < qe {
                decision = cx.mps;
                cx.index = next_mps;
            } else {
                decision = 1 - cx.mps;
                if switch == 1 {
                    cx.mps = 1 - cx.mps;
                }
                cx.index = next_lps;
            }
            self.a = qe;
            self.renormalize();
        } else {
            self.c -= qe << 16;
            if self.a & 0x8000 == 0 {
                // MPS_EXCHANGE
                if self.a < qe {
                    decision = 1 - cx.mps;
                    if switch == 1 {
                        cx.mps = 1 - cx.mps;
                    }
                    cx.index = next_lps;
                } else {
                    decision = cx.mps;
                    cx.index = next_mps;
                }
                self.renormalize();
            } else {
                decision = cx.mps;
            }
        }
        decision
    }
}

/// The 16 pixels the context of template 0 is made of, as (x, y) offsets from the pixel being
/// decoded, in the standard's bit order: the first entry is the context's lowest bit. `None`
/// stands for an adaptive pixel, numbered as the segment lists them (T.88 6.2.5.3, Figure 3).
const TEMPLATE_0: [Option<(i32, i32)>; 16] = [
    Some((-1, 0)),
    Some((-2, 0)),
    Some((-3, 0)),
    Some((-4, 0)),
    None, // A1
    Some((2, -1)),
    Some((1, -1)),
    Some((0, -1)),
    Some((-1, -1)),
    Some((-2, -1)),
    None, // A2
    None, // A3
    Some((1, -2)),
    Some((0, -2)),
    Some((-1, -2)),
    None, // A4
];

/// The context a row's typical-prediction flag is decoded in under template 0 (T.88 6.2.5.7,
/// Figure 8).
const TYPICAL_ROW_CONTEXT: usize = 0x9B25;

/// How far a pixel the template reads may lie from the one decoded (an adaptive pixel is within
/// 128 columns and 128 rows).
const REACH: usize = 128;

/// The parameters of a generic region segment (T.88 7.4.6.2).
struct GenericRegion<'a> {
    width: usize,
    height: usize,
    typical_prediction: bool,
    adaptive_pixels: [(i32, i32); 4],
    data: &'a [u8],
}

impl GenericRegion<'_> {
    /// The region as 1-bit PDF samples: the generic region decoding procedure (T.88 6.2.5.7),
    /// then the pixels inverted (a PDF's /JBIG2Decode hands black over as 0) and packed to
    /// bytes, most significant bit first, with the bits that pad each row to a byte clear.
    fn decode_samples(&self) -> Option<Vec<u8>> {
        // Pixels are read from a copy of the bitmap with `REACH` white pixels around it, so a
        // pixel outside the bitmap reads as 0 without any test. Cap the padded canvas so skinny
        // extreme-aspect-ratio bitmaps (e.g. 1 x 134M) cannot trigger multi-GiB OOM aborts.
        const MAX_CANVAS_BYTES: usize = 256 << 20;
        let stride = self.width.checked_add(2 * REACH)?;
        let total = stride.checked_mul(self.height.checked_add(REACH)?)?;
        if total > MAX_CANVAS_BYTES {
            return None;
        }
        let mut canvas = Vec::new();
        canvas.try_reserve_exact(total).ok()?;
        canvas.resize(total, 0u8);
        let mut adaptive = self.adaptive_pixels.iter();
        let deltas = TEMPLATE_0
            .iter()
            .map(|pixel| match pixel {
                Some(offset) => Some(*offset),
                None => adaptive.next().copied(),
            })
            .map(|offset| offset.map(|(dx, dy)| dy as isize * stride as isize + dx as isize))
            .collect::<Option<Vec<_>>>()?;

        let mut statistics = vec![Statistics::default(); 1 << TEMPLATE_0.len()];
        let mut decoder = MqDecoder::new(self.data);
        let mut line_is_typical = false;
        for y in 0..self.height {
            let row = (y + REACH) * stride + REACH;
            if self.typical_prediction {
                let flip = decoder.decode(&mut statistics[TYPICAL_ROW_CONTEXT]);
                line_is_typical ^= flip == 1;
            }
            if line_is_typical {
                canvas.copy_within(row - stride..row - stride + self.width, row);
                continue;
            }
            for x in 0..self.width {
                let at = (row + x) as isize;
                let mut context = 0usize;
                for (bit, delta) in deltas.iter().enumerate() {
                    context |= usize::from(canvas[(at + delta) as usize]) << bit;
                }
                canvas[row + x] = decoder.decode(&mut statistics[context]);
            }
        }

        let row_bytes = self.width.div_ceil(8);
        let mut samples = vec![0u8; row_bytes * self.height];
        for y in 0..self.height {
            let row = (y + REACH) * stride + REACH;
            for x in 0..self.width {
                if canvas[row + x] == 0 {
                    samples[y * row_bytes + x / 8] |= 0x80 >> (x % 8);
                }
            }
        }
        Some(samples)
    }
}

fn be_u32(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(..4)?.try_into().ok()?))
}

/// Decodes an embedded JBIG2 stream (what /JBIG2Decode reads) to the 1-bit samples of a PDF image
/// of `width` x `height` pixels: rows packed to bytes, black as 0, the bits that pad each row to
/// a byte clear. None for anything but one blank page of exactly that size and one generic
/// region that covers it, in the form `jbig2.rs` writes.
pub fn decode_pdf_image(stream: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let (columns, rows) = (width as usize, height as usize);
    let mut page_seen = false;
    let mut samples = None;
    let mut at = 0usize;
    while at < stream.len() {
        // Segment header (T.88 7.2): number, flags, referred-to segments, page, data length.
        let flags = *stream.get(at + 4)?;
        let kind = flags & 0x3F;
        let page_association_size = if flags & 0x40 != 0 { 4 } else { 1 };
        if *stream.get(at + 5)? >> 5 != 0 {
            return None;
        }
        let length_at = at + 6 + page_association_size;
        let length = be_u32(stream.get(length_at..)?)? as usize;
        let data = stream.get(length_at + 4..(length_at + 4).checked_add(length)?)?;
        at = length_at + 4 + length;
        match kind {
            // Page information (T.88 7.4.8): size, resolution, flags, striping.
            48 => {
                let default_pixel = (*data.get(16)? >> 2) & 1;
                if page_seen
                    || data.len() != 19
                    || (be_u32(data)? as usize, be_u32(&data[4..])? as usize) != (columns, rows)
                    || default_pixel != 0
                {
                    return None;
                }
                page_seen = true;
            }
            // Immediate (lossless) generic region: region information, flags, adaptive pixels,
            // data.
            38 | 39 => {
                if !page_seen || samples.is_some() {
                    return None;
                }
                let region_size = (be_u32(data)? as usize, be_u32(&data[4..])? as usize);
                let origin = (be_u32(&data[8..])?, be_u32(&data[12..])?);
                let combination = *data.get(16)? & 7;
                let region_flags = *data.get(17)?;
                // The whole page, put on the blank page with OR or REPLACE; arithmetic coding
                // under template 0 (no MMR, no extended template).
                if region_size != (columns, rows)
                    || origin != (0, 0)
                    || !matches!(combination, 0 | 4)
                    || region_flags & 0x17 != 0
                {
                    return None;
                }
                let mut adaptive_pixels = [(0, 0); 4];
                for (index, pixel) in adaptive_pixels.iter_mut().enumerate() {
                    let pair = data.get(18 + 2 * index..20 + 2 * index)?;
                    *pixel = (i32::from(pair[0] as i8), i32::from(pair[1] as i8));
                    if pixel.1 > 0 || (pixel.1 == 0 && pixel.0 >= 0) {
                        // A pixel not decoded yet.
                        return None;
                    }
                }
                let region = GenericRegion {
                    width: columns,
                    height: rows,
                    typical_prediction: region_flags & 8 != 0,
                    adaptive_pixels,
                    data: data.get(26..)?,
                };
                samples = Some(region.decode_samples()?);
            }
            // End of page, end of file: nothing to read.
            49 | 51 => {}
            _ => return None,
        }
    }
    samples
}
