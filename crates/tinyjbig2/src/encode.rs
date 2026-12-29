//! A lossless JBIG2 encoder for the 1-bit images of a PDF (ITU-T T.88, generic region coding).
//!
//! A PDF stores JBIG2 as an embedded stream (ISO 32000-1, 7.4.7): segments one after another, each a
//! header and its data, with no file header and no end-of-page or end-of-file segment. This
//! module writes two: the page information segment, and one immediate lossless generic region
//! that covers the page. The region is coded with the MQ arithmetic coder of Annex E under
//! template 0 (16 pixels of context) and the nominal adaptive pixels, optionally with typical
//! prediction (TPGDON), where a row equal to the row above costs one flag.
//!
//! The decoder that checks the result, `jbig2_decode`, is written from the decoding procedures
//! of the standard and shares no code with this file.
//!
//! Pixel convention: the standard calls a black pixel 1. A PDF's /JBIG2Decode filter hands the
//! image to the rest of the PDF with black as 0 (ISO 32000-1, 7.4.7), so an image whose samples
//! are the bits `s` is coded as the bitmap `1 - s`, and every function here takes and returns
//! samples as a PDF stores them: rows packed to bytes, most significant bit first.

/// Probability estimation table (T.88 Table E.1): for each of the 47 states the probability of the
/// less probable symbol `Qe`, the next state after a more probable symbol and after a less
/// probable one, and whether the meaning of the more probable symbol flips on the latter.
const QE_TABLE: [(u16, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0AC1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1C01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1C01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0AC1, 31, 28, false),
    (0x09C1, 32, 29, false),
    (0x08A1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02A1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

/// A context's state packed in one byte: the table index doubled, plus the current meaning of
/// the more probable symbol. These are the table's rows for each of the 94 packed states.
struct PackedStates {
    qe: [u16; 94],
    after_mps: [u8; 94],
    after_lps: [u8; 94],
}

const fn pack_states() -> PackedStates {
    let mut packed = PackedStates {
        qe: [0; 94],
        after_mps: [0; 94],
        after_lps: [0; 94],
    };
    let mut state = 0;
    while state < 94 {
        let (index, mps) = (state / 2, (state % 2) as u8);
        let (qe, next_mps, next_lps, switch) = QE_TABLE[index];
        packed.qe[state] = qe;
        packed.after_mps[state] = next_mps * 2 + mps;
        let flipped = if switch { 1 - mps } else { mps };
        packed.after_lps[state] = next_lps * 2 + flipped;
        state += 1;
    }
    packed
}

static PACKED: PackedStates = pack_states();

/// The MQ encoder (T.88 Annex E.2). Contexts are bytes holding a packed state, zero at the start
/// of every region (state 0, more probable symbol 0).
pub struct MqEncoder {
    /// The interval size, between 0x8000 and 0xFFFF between symbols.
    a: u32,
    /// The code register: 28 bits, the top one a carry into the byte before.
    c: u32,
    /// Shifts left before the next byte leaves `c`.
    ct: u32,
    /// The bytes written. The first is the byte "before the stream" the standard's BP starts on;
    /// it stays zero (no carry can reach it) and is dropped at the end.
    out: Vec<u8>,
}

impl MqEncoder {
    pub fn new() -> Self {
        Self {
            a: 0x8000,
            c: 0,
            ct: 12,
            out: vec![0],
        }
    }

    /// Codes `bit` (0 or 1) in the context held in `cx`.
    #[inline]
    pub fn encode(&mut self, cx: &mut u8, bit: u8) {
        let state = usize::from(*cx);
        let qe = u32::from(PACKED.qe[state]);
        self.a -= qe;
        if bit == (*cx & 1) {
            // CODEMPS
            if self.a & 0x8000 == 0 {
                if self.a < qe {
                    self.a = qe;
                } else {
                    self.c += qe;
                }
                *cx = PACKED.after_mps[state];
                self.renormalize();
            } else {
                self.c += qe;
            }
        } else {
            // CODELPS
            if self.a < qe {
                self.c += qe;
            } else {
                self.a = qe;
            }
            *cx = PACKED.after_lps[state];
            self.renormalize();
        }
    }

    fn renormalize(&mut self) {
        loop {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byte_out();
            }
            if self.a & 0x8000 != 0 {
                break;
            }
        }
    }

    fn byte_out(&mut self) {
        let last = self.out.len() - 1;
        if self.out[last] == 0xFF {
            // After a 0xFF the next byte keeps its top bit free for a carry.
            self.out.push((self.c >> 20) as u8);
            self.c &= 0xF_FFFF;
            self.ct = 7;
            return;
        }
        if self.c < 0x800_0000 {
            self.out.push((self.c >> 19) as u8);
            self.c &= 0x7_FFFF;
            self.ct = 8;
            return;
        }
        // The carry bit is set: it goes into the byte already written.
        self.out[last] += 1;
        if self.out[last] == 0xFF {
            self.c &= 0x7FF_FFFF;
            self.out.push((self.c >> 20) as u8);
            self.c &= 0xF_FFFF;
            self.ct = 7;
        } else {
            self.out.push((self.c >> 19) as u8);
            self.c &= 0x7_FFFF;
            self.ct = 8;
        }
    }

    /// FLUSH (T.88 E.2.9): sets as many low bits of the code register as keep it inside the
    /// interval, writes out what is left, and ends the data with the marker 0xFF 0xAC.
    pub fn finish(mut self) -> Vec<u8> {
        let upper = self.c + self.a;
        self.c |= 0xFFFF;
        if self.c >= upper {
            self.c -= 0x8000;
        }
        self.c <<= self.ct;
        self.byte_out();
        self.c <<= self.ct;
        self.byte_out();
        if self.out[self.out.len() - 1] != 0xFF {
            self.out.push(0xFF);
        }
        self.out.push(0xAC);
        self.out.remove(0);
        self.out
    }
}

/// The context that codes the typical-prediction flag of a row under template 0 (T.88 6.2.5.7,
/// Figure 8), in the numbering of the 16 template pixels below.
const TYPICAL_ROW_CONTEXT: usize = 0x9B25;

/// Extra pixels at each end of a row buffer, so that the template reads never leave it.
const MARGIN: usize = 4;

/// The pixels of row `y` as coding values, 1 for black, in `row[MARGIN..MARGIN + width]`; the
/// margins stay zero (white), as the standard reads pixels outside the bitmap.
fn unpack_row(samples: &[u8], stride: usize, y: usize, width: usize, row: &mut [u8]) {
    let packed = &samples[y * stride..(y + 1) * stride];
    for (x, pixel) in row[MARGIN..MARGIN + width].iter_mut().enumerate() {
        *pixel = 1 - ((packed[x / 8] >> (7 - x % 8)) & 1);
    }
}

/// The arithmetic-coded data of a generic region under template 0 with the nominal adaptive
/// pixels A1 (3, -1), A2 (-3, -1), A3 (2, -2) and A4 (-2, -2), which make the template three
/// runs of adjacent pixels: five in the row two above, seven in the row above, four before the
/// pixel. The context is those 16 pixels, the row two above first and the pixel to the left last.
fn encode_template0(samples: &[u8], width: usize, height: usize, typical: bool) -> Vec<u8> {
    let stride = width.div_ceil(8);
    let mut contexts = vec![0u8; 1 << 16];
    let mut coder = MqEncoder::new();
    let blank = vec![0u8; width + 2 * MARGIN];
    let mut above2 = blank.clone();
    let mut above1 = blank.clone();
    let mut current = blank;
    let mut repeating = false;
    for y in 0..height {
        unpack_row(samples, stride, y, width, &mut current);
        if typical {
            let same_as_above = current == above1;
            coder.encode(
                &mut contexts[TYPICAL_ROW_CONTEXT],
                u8::from(same_as_above != repeating),
            );
            repeating = same_as_above;
            if same_as_above {
                std::mem::swap(&mut above2, &mut above1);
                std::mem::swap(&mut above1, &mut current);
                continue;
            }
        }
        let at = |row: &[u8], x: usize| usize::from(row[MARGIN + x]);
        // Windows over the rows, advanced one pixel at a time: x - 2 ..= x + 2 two rows up,
        // x - 3 ..= x + 3 one row up, and x - 4 ..= x - 1 in the row itself.
        let mut two_up = (at(&above2, 0) << 2) | (at(&above2, 1) << 1) | at(&above2, 2);
        let mut one_up =
            (at(&above1, 0) << 3) | (at(&above1, 1) << 2) | (at(&above1, 2) << 1) | at(&above1, 3);
        let mut before = 0usize;
        for x in 0..width {
            let context = (two_up << 11) | (one_up << 4) | before;
            let bit = current[MARGIN + x];
            coder.encode(&mut contexts[context], bit);
            two_up = ((two_up << 1) | usize::from(above2[MARGIN + x + 3])) & 0x1F;
            one_up = ((one_up << 1) | usize::from(above1[MARGIN + x + 4])) & 0x7F;
            before = ((before << 1) | usize::from(bit)) & 0xF;
        }
        std::mem::swap(&mut above2, &mut above1);
        std::mem::swap(&mut above1, &mut current);
    }
    coder.finish()
}

/// A segment (T.88 7.2): number, type, no referred-to segments, page 1, data length, data.
fn write_segment(out: &mut Vec<u8>, number: u32, kind: u8, data: &[u8]) {
    out.extend_from_slice(&number.to_be_bytes());
    out.push(kind);
    out.push(0);
    out.push(1);
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(data);
}

const PAGE_INFORMATION: u8 = 48;
const IMMEDIATE_LOSSLESS_GENERIC_REGION: u8 = 39;

/// The nominal adaptive pixel positions of template 0 (T.88 Figure 3), as the segment lists them.
const NOMINAL_ADAPTIVE_PIXELS: [(i8, i8); 4] = [(3, -1), (-3, -1), (2, -2), (-2, -2)];

/// The embedded JBIG2 stream for `samples`, a `width` x `height` image of 1-bit PDF samples
/// (rows packed to bytes), coded with typical prediction when `typical`. None for an empty or
/// short image.
pub fn encode_pdf_image_with(
    samples: &[u8],
    width: u32,
    height: u32,
    typical: bool,
) -> Option<Vec<u8>> {
    let (columns, rows) = (width as usize, height as usize);
    if columns == 0 || rows == 0 || samples.len() < columns.div_ceil(8) * rows {
        return None;
    }
    let mut page = Vec::with_capacity(19);
    page.extend_from_slice(&width.to_be_bytes());
    page.extend_from_slice(&height.to_be_bytes());
    // Resolution unknown, flags: eventually lossless, white default pixel, no striping.
    page.extend_from_slice(&[0; 8]);
    page.push(0x01);
    page.extend_from_slice(&[0, 0]);

    let mut region = Vec::new();
    region.extend_from_slice(&width.to_be_bytes());
    region.extend_from_slice(&height.to_be_bytes());
    region.extend_from_slice(&[0; 8]);
    // Combined onto the blank page with OR; arithmetic coding, template 0, typical prediction.
    region.push(0);
    region.push(u8::from(typical) << 3);
    for (x, y) in NOMINAL_ADAPTIVE_PIXELS {
        region.push(x as u8);
        region.push(y as u8);
    }
    region.extend_from_slice(&encode_template0(samples, columns, rows, typical));

    let mut stream = Vec::with_capacity(region.len() + 64);
    write_segment(&mut stream, 0, PAGE_INFORMATION, &page);
    write_segment(&mut stream, 1, IMMEDIATE_LOSSLESS_GENERIC_REGION, &region);
    Some(stream)
}

/// The smaller of the embedded JBIG2 streams for `samples` with and without typical prediction.
pub fn encode_pdf_image(samples: &[u8], width: u32, height: u32) -> Option<Vec<u8>> {
    let plain = encode_pdf_image_with(samples, width, height, false)?;
    let predicted = encode_pdf_image_with(samples, width, height, true)?;
    Some(if predicted.len() < plain.len() {
        predicted
    } else {
        plain
    })
}
