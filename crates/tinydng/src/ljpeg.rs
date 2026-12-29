//! Pure-Rust ITU-T T.81 Lossless JPEG (SOF3) encoder and decoder for DNG / Apple ProRAW.
//!
//! Features:
//! - Full SOF3 decoder: precision 2..=16 bits, 1..=4 components, arbitrary `H/V` sampling,
//!   all 7 predictors (P1..P7), point transform `Al`, restart intervals (`DRI`/`RSTm`),
//!   and the Adobe DNG 16-bit `SSSS = 16` (`diff = -32768`, 0 extra bits) rule.
//! - Optimal SOF3 encoder: exact length-limited (<= 16-bit) canonical Huffman tables via
//!   Package-Merge with ITU-T T.81 Section C.2 all-ones reservation, per-tile evaluation of
//!   predictors P1/P2/P4/P5/P6/P7, and automatic shared-vs-per-component DHT selection.
//! - Bayer CFA 2x2 same-color layout (`X = tile_w, Y = tile_h / 2, Nf = 2`), aligning both
//!   horizontal and vertical neighbors to identical CFA color channels while keeping the
//!   decoded stream strictly row-major per the Adobe DNG specification.

use crate::Error;

const SOI: u8 = 0xD8;
const EOI: u8 = 0xD9;
const SOF3: u8 = 0xC3;
const DHT: u8 = 0xC4;
const SOS: u8 = 0xDA;
const DRI: u8 = 0xDD;
const RST0: u8 = 0xD0;
const RST7: u8 = 0xD7;

/// Decoded Lossless JPEG (SOF3) frame metadata and linear row-major samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedLjpeg {
    pub width: usize,
    pub height: usize,
    pub components: usize,
    pub precision: u8,
    pub predictor: u8,
    pub samples: Vec<u16>,
}

/// Quick probe: returns true if `bytes` begins with `SOI` and contains a `SOF3` marker
/// before `SOS` (distinguishing lossless RAW tiles from lossy baseline/progressive JPEG previews).
pub fn is_lossless_jpeg(bytes: &[u8]) -> bool {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != SOI {
        return false;
    }
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        if bytes[i] != 0xFF {
            return false;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            return false;
        }
        let marker = bytes[i];
        i += 1;
        match marker {
            SOF3 => return true,
            SOS | EOI => return false,
            0xC0..=0xC2 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return false,
            RST0..=RST7 | 0x01 => continue,
            _ => {
                if i + 2 > bytes.len() {
                    return false;
                }
                let len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
                if len < 2 || i + len > bytes.len() {
                    return false;
                }
                i += len;
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
struct ComponentSpec {
    id: u8,
    h: usize,
    v: usize,
}

#[derive(Clone)]
struct HuffTable {
    /// Fast lookup for codes <= 10 bits: `(symbol, bit_length)`. `bit_length == 0` means slow path.
    fast: [(u8, u8); 1024],
    /// Canonical decode tables indexed by bit length 1..=16.
    maxcode: [i32; 17],
    valoffset: [i32; 17],
    symbols: Vec<u8>,
}

impl HuffTable {
    fn from_dht(counts: &[u8; 16], symbols: &[u8]) -> Result<Self, Error> {
        let mut fast = [(0u8, 0u8); 1024];
        let mut maxcode = [-1i32; 17];
        let mut valoffset = [0i32; 17];
        let mut code: i32 = 0;
        let mut sym_idx: usize = 0;

        for bits in 1..=16usize {
            let count = usize::from(counts[bits - 1]);
            if sym_idx + count > symbols.len() {
                return Err(Error::Invalid("truncated DHT symbol table"));
            }
            if count > 0 {
                valoffset[bits] = sym_idx as i32 - code;
                if bits <= 10 {
                    let shift = 10 - bits;
                    let fill = 1usize << shift;
                    for j in 0..count {
                        let sym = symbols[sym_idx + j];
                        let base = ((code + j as i32) as usize) << shift;
                        if base + fill > fast.len() {
                            return Err(Error::Invalid("Huffman code overflow"));
                        }
                        for entry in &mut fast[base..base + fill] {
                            *entry = (sym, bits as u8);
                        }
                    }
                }
                code += count as i32;
                maxcode[bits] = code - 1;
                sym_idx += count;
            }
            code <<= 1;
        }
        if code > (1 << 17) {
            return Err(Error::Invalid("oversubscribed Huffman table"));
        }
        Ok(Self {
            fast,
            maxcode,
            valoffset,
            symbols: symbols.to_vec(),
        })
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    hit_marker: bool,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            hit_marker: false,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.bits <= 56 && !self.hit_marker {
            if self.pos >= self.data.len() {
                self.hit_marker = true;
                break;
            }
            let b = self.data[self.pos];
            if b == 0xFF {
                if self.pos + 1 >= self.data.len() {
                    self.hit_marker = true;
                    break;
                }
                let next = self.data[self.pos + 1];
                if next == 0x00 {
                    self.pos += 2;
                    self.buf = (self.buf << 8) | 0xFF;
                    self.bits += 8;
                } else if next == 0xFF {
                    self.pos += 1;
                } else {
                    // Encountered a real marker (RSTm or EOI). Leave `pos` at 0xFF.
                    self.hit_marker = true;
                    break;
                }
            } else {
                self.pos += 1;
                self.buf = (self.buf << 8) | u64::from(b);
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    fn decode_huff(&mut self, table: &HuffTable) -> Result<u8, Error> {
        if self.bits < 16 {
            self.refill();
        }
        if self.bits >= 10 {
            let idx = ((self.buf >> (self.bits - 10)) & 0x3FF) as usize;
            let (sym, len) = table.fast[idx];
            if len != 0 {
                self.bits -= u32::from(len);
                return Ok(sym);
            }
        }
        let mut code: i32 = 0;
        for len in 1..=16usize {
            if self.bits == 0 {
                self.refill();
                if self.bits == 0 {
                    return Err(Error::Invalid("unexpected EOF in lossless JPEG scan"));
                }
            }
            self.bits -= 1;
            let bit = ((self.buf >> self.bits) & 1) as i32;
            code = (code << 1) | bit;
            if code <= table.maxcode[len] {
                let idx = (code + table.valoffset[len]) as usize;
                return table
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or(Error::Invalid("invalid Huffman symbol index"));
            }
        }
        Err(Error::Invalid("invalid Huffman code in lossless JPEG scan"))
    }

    #[inline(always)]
    fn read_bits(&mut self, count: u32) -> Result<u32, Error> {
        if count == 0 {
            return Ok(0);
        }
        if self.bits < count {
            self.refill();
        }
        if self.bits < count {
            return Err(Error::Invalid("unexpected EOF reading lossless JPEG extra bits"));
        }
        self.bits -= count;
        let mask = (1u64 << count) - 1;
        Ok(((self.buf >> self.bits) & mask) as u32)
    }

    fn consume_restart_marker(&mut self) -> Result<(), Error> {
        // Discard any remaining padding bits in the current byte.
        self.bits = 0;
        self.buf = 0;
        self.hit_marker = false;
        while self.pos + 1 < self.data.len() && self.data[self.pos] == 0xFF {
            let m = self.data[self.pos + 1];
            if m == 0xFF {
                self.pos += 1;
                continue;
            }
            if (RST0..=RST7).contains(&m) {
                self.pos += 2;
                return Ok(());
            }
            break;
        }
        Ok(())
    }
}

#[inline(always)]
fn decode_diff(reader: &mut BitReader<'_>, table: &HuffTable) -> Result<i32, Error> {
    let ssss = reader.decode_huff(table)?;
    match ssss {
        0 => Ok(0),
        16 => Ok(-32768),
        1..=15 => {
            let bits = u32::from(ssss);
            let v = reader.read_bits(bits)? as i32;
            let half = 1i32 << (bits - 1);
            if v < half {
                Ok(v - ((1i32 << bits) - 1))
            } else {
                Ok(v)
            }
        }
        _ => Err(Error::Invalid("invalid lossless JPEG difference category")),
    }
}

#[inline(always)]
fn predict(predictor: u8, ra: i32, rb: i32, rc: i32) -> i32 {
    match predictor {
        1 => ra,
        2 => rb,
        3 => rc,
        4 => ra + rb - rc,
        5 => ra + ((rb - rc) >> 1),
        6 => rb + ((ra - rc) >> 1),
        7 => (ra + rb) >> 1,
        _ => ra,
    }
}

const MAX_SOF3_SAMPLES: usize = 200_000_000;

/// Decode a Lossless JPEG (ITU-T T.81 SOF3) codestream into row-major `u16` samples.
pub fn decode(bytes: &[u8]) -> Result<DecodedLjpeg, Error> {
    decode_bounded(bytes, MAX_SOF3_SAMPLES)
}

/// Decode a Lossless JPEG (ITU-T T.81 SOF3) codestream, rejecting headers whose sample count
/// exceeds `max_samples` before allocating the output buffer.
pub fn decode_bounded(bytes: &[u8], max_samples: usize) -> Result<DecodedLjpeg, Error> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != SOI {
        return Err(Error::Invalid("missing JPEG SOI marker"));
    }

    let mut pos = 2usize;
    let mut precision: u8 = 0;
    let mut width: usize = 0;
    let mut height: usize = 0;
    let mut comps: Vec<ComponentSpec> = Vec::new();
    let mut tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut restart_interval: usize = 0;

    let mut scan_tables: Vec<usize> = Vec::new();
    let mut predictor: u8 = 0;
    let mut point_transform: u8 = 0;
    let mut found_sos = false;

    while pos + 1 < bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(Error::Invalid("expected JPEG marker prefix"));
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(Error::Invalid("truncated JPEG marker"));
        }
        let marker = bytes[pos];
        pos += 1;

        match marker {
            EOI => return Err(Error::Invalid("JPEG EOI before SOS")),
            RST0..=RST7 | 0x01 => continue,
            SOF3 => {
                if pos + 2 > bytes.len() {
                    return Err(Error::Invalid("truncated SOF3 header"));
                }
                let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if len < 8 || pos + len > bytes.len() {
                    return Err(Error::Invalid("invalid SOF3 length"));
                }
                let body = &bytes[pos + 2..pos + len];
                precision = body[0];
                if !(2..=16).contains(&precision) {
                    return Err(Error::Unsupported("unsupported SOF3 precision"));
                }
                height = usize::from(u16::from_be_bytes([body[1], body[2]]));
                width = usize::from(u16::from_be_bytes([body[3], body[4]]));
                let nf = usize::from(body[5]);
                if width == 0 || height == 0 || !(1..=4).contains(&nf) || body.len() != 6 + nf * 3 {
                    return Err(Error::Invalid("invalid SOF3 geometry"));
                }
                comps.clear();
                for c in 0..nf {
                    let id = body[6 + c * 3];
                    let hv = body[7 + c * 3];
                    let h = usize::from(hv >> 4);
                    let v = usize::from(hv & 0x0F);
                    if h == 0 || v == 0 || h > 4 || v > 4 {
                        return Err(Error::Invalid("invalid SOF3 sampling factor"));
                    }
                    comps.push(ComponentSpec { id, h, v });
                }
                pos += len;
            }
            0xC0..=0xC2 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(Error::Unsupported("non-lossless JPEG frame marker"));
            }
            DHT => {
                if pos + 2 > bytes.len() {
                    return Err(Error::Invalid("truncated DHT segment"));
                }
                let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if len < 19 || pos + len > bytes.len() {
                    return Err(Error::Invalid("invalid DHT length"));
                }
                let mut cur = pos + 2;
                let end = pos + len;
                while cur < end {
                    if cur + 17 > end {
                        return Err(Error::Invalid("truncated DHT table header"));
                    }
                    let tc_th = bytes[cur];
                    let th = usize::from(tc_th & 0x0F);
                    if th >= 4 {
                        return Err(Error::Invalid("invalid DHT table index"));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&bytes[cur + 1..cur + 17]);
                    let num_syms: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    cur += 17;
                    if cur + num_syms > end {
                        return Err(Error::Invalid("truncated DHT symbols"));
                    }
                    tables[th] = Some(HuffTable::from_dht(&counts, &bytes[cur..cur + num_syms])?);
                    cur += num_syms;
                }
                pos += len;
            }
            DRI => {
                if pos + 4 > bytes.len() {
                    return Err(Error::Invalid("truncated DRI segment"));
                }
                let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if len != 4 {
                    return Err(Error::Invalid("invalid DRI length"));
                }
                restart_interval = usize::from(u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]));
                pos += len;
            }
            SOS => {
                if comps.is_empty() {
                    return Err(Error::Invalid("SOS before SOF3"));
                }
                if pos + 2 > bytes.len() {
                    return Err(Error::Invalid("truncated SOS header"));
                }
                let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if len < 6 || pos + len > bytes.len() {
                    return Err(Error::Invalid("invalid SOS length"));
                }
                let body = &bytes[pos + 2..pos + len];
                let ns = usize::from(body[0]);
                if ns != comps.len() || body.len() != 4 + ns * 2 {
                    return Err(Error::Unsupported("partial or malformed SOS scan"));
                }
                scan_tables.clear();
                for j in 0..ns {
                    let cs = body[1 + j * 2];
                    let td_ta = body[2 + j * 2];
                    let td = usize::from(td_ta >> 4);
                    if comps[j].id != cs || td >= 4 || tables[td].is_none() {
                        return Err(Error::Invalid("invalid SOS component or Huffman table"));
                    }
                    scan_tables.push(td);
                }
                predictor = body[1 + ns * 2];
                point_transform = body[3 + ns * 2] & 0x0F;
                if !(1..=7).contains(&predictor) || point_transform >= precision {
                    return Err(Error::Invalid("invalid SOS predictor or point transform"));
                }
                pos += len;
                found_sos = true;
                break;
            }
            _ => {
                if pos + 2 > bytes.len() {
                    return Err(Error::Invalid("truncated JPEG segment"));
                }
                let len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if len < 2 || pos + len > bytes.len() {
                    return Err(Error::Invalid("invalid JPEG segment length"));
                }
                pos += len;
            }
        }
    }

    if !found_sos {
        return Err(Error::Invalid("missing SOS marker in lossless JPEG"));
    }

    let nf = comps.len();
    let unit_sampling = comps.iter().all(|c| c.h == 1 && c.v == 1);
    let init_pred = 1i32 << (precision - point_transform - 1);
    let mut reader = BitReader::new(bytes, pos);

    if unit_sampling {
        let total = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(nf))
            .ok_or(Error::Invalid("SOF3 sample count overflow"))?;
        if total > max_samples.min(MAX_SOF3_SAMPLES) {
            return Err(Error::Invalid("SOF3 sample count exceeds limit"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| Error::Invalid("SOF3 output buffer allocation failed"))?;
        out.resize(total, 0u16);
        let row_stride = width * nf;
        let table_refs: Vec<&HuffTable> = scan_tables
            .iter()
            .map(|&idx| tables[idx].as_ref().unwrap())
            .collect();

        let mut mcus_until_restart = restart_interval;
        let mut restart_row_start = true;
        let mut row_since_restart = 0usize;

        for y in 0..height {
            let row_base = y * row_stride;
            for x in 0..width {
                if restart_interval > 0 && mcus_until_restart == 0 {
                    reader.consume_restart_marker()?;
                    mcus_until_restart = restart_interval;
                    restart_row_start = true;
                    row_since_restart = 0;
                }
                let px_base = row_base + x * nf;
                for c in 0..nf {
                    let pred = if restart_row_start || (x == 0 && row_since_restart == 0) {
                        init_pred
                    } else if row_since_restart == 0 {
                        i32::from(out[px_base - nf + c])
                    } else if x == 0 {
                        i32::from(out[px_base - row_stride + c])
                    } else {
                        let ra = i32::from(out[px_base - nf + c]);
                        let rb = i32::from(out[px_base - row_stride + c]);
                        let rc = i32::from(out[px_base - row_stride - nf + c]);
                        predict(predictor, ra, rb, rc)
                    };
                    let diff = decode_diff(&mut reader, table_refs[c])?;
                    out[px_base + c] = (pred.wrapping_add(diff) & 0xFFFF) as u16;
                }
                restart_row_start = false;
                if restart_interval > 0 {
                    mcus_until_restart -= 1;
                }
            }
            row_since_restart += 1;
        }

        if point_transform > 0 {
            let shift = u32::from(point_transform);
            for s in &mut out {
                *s = s.wrapping_shl(shift);
            }
        }

        return Ok(DecodedLjpeg {
            width,
            height,
            components: nf,
            precision,
            predictor,
            samples: out,
        });
    }

    // General MCU sampling (e.g., Canon CR2 / H=2, V=1 or H=2, V=2).
    let max_h = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let mcu_cols = width.div_ceil(max_h);
    let mcu_rows = height.div_ceil(max_v);
    let mcu_samples: usize = comps.iter().map(|c| c.h * c.v).sum();
    let total = mcu_cols
        .checked_mul(mcu_rows)
        .and_then(|n| n.checked_mul(mcu_samples))
        .ok_or(Error::Invalid("SOF3 MCU sample overflow"))?;
    if total > max_samples.min(MAX_SOF3_SAMPLES) {
        return Err(Error::Invalid("SOF3 MCU sample count exceeds limit"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::Invalid("SOF3 MCU output buffer allocation failed"))?;
    let table_refs: Vec<&HuffTable> = scan_tables
        .iter()
        .map(|&idx| tables[idx].as_ref().unwrap())
        .collect();

    // Maintain per-component previous row and current row buffers for exact 2D prediction.
    let mut comp_widths = Vec::with_capacity(nf);
    let mut comp_rows: Vec<Vec<u16>> = Vec::with_capacity(nf);
    let mut comp_prev: Vec<Vec<u16>> = Vec::with_capacity(nf);
    for c in &comps {
        let cw = mcu_cols * c.h;
        comp_widths.push(cw);
        comp_rows.push(vec![0u16; cw * c.v]);
        comp_prev.push(vec![0u16; cw]);
    }

    let mut mcus_until_restart = restart_interval;
    let mut just_restarted = true;

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            if restart_interval > 0 && mcus_until_restart == 0 {
                reader.consume_restart_marker()?;
                mcus_until_restart = restart_interval;
                just_restarted = true;
            }
            for (ci, spec) in comps.iter().enumerate() {
                let cw = comp_widths[ci];
                for vy in 0..spec.v {
                    let cy = my * spec.v + vy;
                    for hx in 0..spec.h {
                        let cx = mx * spec.h + hx;
                        let pred = if just_restarted && vy == 0 && hx == 0 {
                            init_pred
                        } else if cy == 0 {
                            i32::from(comp_rows[ci][vy * cw + cx - 1])
                        } else if cx == 0 {
                            let above = if vy == 0 {
                                comp_prev[ci][0]
                            } else {
                                comp_rows[ci][(vy - 1) * cw]
                            };
                            i32::from(above)
                        } else {
                            let ra = i32::from(comp_rows[ci][vy * cw + cx - 1]);
                            let (rb, rc) = if vy == 0 {
                                (i32::from(comp_prev[ci][cx]), i32::from(comp_prev[ci][cx - 1]))
                            } else {
                                (
                                    i32::from(comp_rows[ci][(vy - 1) * cw + cx]),
                                    i32::from(comp_rows[ci][(vy - 1) * cw + cx - 1]),
                                )
                            };
                            predict(predictor, ra, rb, rc)
                        };
                        let diff = decode_diff(&mut reader, table_refs[ci])?;
                        let val = (pred.wrapping_add(diff) & 0xFFFF) as u16;
                        comp_rows[ci][vy * cw + cx] = val;
                        out.push(val);
                    }
                }
            }
            just_restarted = false;
            if restart_interval > 0 {
                mcus_until_restart -= 1;
            }
        }
        // Save last sub-row of each component into `comp_prev`.
        for (ci, spec) in comps.iter().enumerate() {
            let cw = comp_widths[ci];
            let last_start = (spec.v - 1) * cw;
            comp_prev[ci].copy_from_slice(&comp_rows[ci][last_start..last_start + cw]);
        }
    }

    if point_transform > 0 {
        let shift = u32::from(point_transform);
        for s in &mut out {
            *s = s.wrapping_shl(shift);
        }
    }

    Ok(DecodedLjpeg {
        width,
        height,
        components: nf,
        precision,
        predictor,
        samples: out,
    })
}

/// Difference category `SSSS` (`0..=16`) and extra bits for a signed 16-bit wrapped delta.
#[inline(always)]
fn encode_diff_parts(diff: i32) -> (u8, u16) {
    if diff == 0 {
        return (0, 0);
    }
    if diff == -32768 {
        return (16, 0);
    }
    if diff > 0 {
        let u = diff as u16;
        let ssss = (16 - u.leading_zeros()) as u8;
        (ssss, u)
    } else {
        let abs = (-diff) as u16;
        let ssss = (16 - abs.leading_zeros()) as u8;
        let extra = (diff + ((1i32 << ssss) - 1)) as u16;
        (ssss, extra)
    }
}

/// Optimal canonical Huffman encoder table for categories `0..=16` (length <= 16, no all-ones code).
#[derive(Clone)]
struct EncHuffTable {
    counts: [u8; 16],
    symbols: Vec<u8>,
    codes: [u16; 17],
    lengths: [u8; 17],
}

impl EncHuffTable {
    /// Build a Kraft-optimal length-limited (<= 16 bits) Huffman table using Package-Merge.
    ///
    /// Includes a weight-0 dummy symbol that always receives the all-ones code of the longest
    /// length and is then stripped, guaranteeing ITU-T T.81 Section C.2 compliance.
    fn from_histogram(hist: &[u64; 17]) -> Self {
        let mut active: Vec<(u8, u64)> = hist
            .iter()
            .enumerate()
            .filter_map(|(sym, &cnt)| (cnt > 0).then_some((sym as u8, cnt)))
            .collect();

        if active.is_empty() {
            // Degenerate empty table: emit single dummy symbol 0 with length 1 (code 0).
            let mut counts = [0u8; 16];
            counts[0] = 1;
            let mut lengths = [0u8; 17];
            lengths[0] = 1;
            return Self {
                counts,
                symbols: vec![0],
                codes: [0u16; 17],
                lengths,
            };
        }

        if active.len() == 1 {
            // Single used symbol gets 1-bit code `0` (all-ones `1` stays unused).
            let sym = active[0].0;
            let mut counts = [0u8; 16];
            counts[0] = 1;
            let mut lengths = [0u8; 17];
            lengths[usize::from(sym)] = 1;
            return Self {
                counts,
                symbols: vec![sym],
                codes: [0u16; 17],
                lengths,
            };
        }

        // Add sentinel dummy symbol `DUMMY = 17` with weight 0 so the all-ones codeword is reserved.
        const DUMMY: usize = 17;
        let mut items: Vec<(u64, Vec<usize>)> = Vec::with_capacity(active.len() + 1);
        // Sort ascending by weight; dummy weight 0 comes strictly first (gets longest code).
        active.sort_by_key(|&(sym, cnt)| (cnt, sym));
        items.push((0, vec![DUMMY]));
        for &(sym, cnt) in &active {
            items.push((cnt, vec![usize::from(sym)]));
        }

        // Package-Merge for max_bits = 16.
        let mut prev: Vec<(u64, Vec<usize>)> = Vec::new();
        for _ in 0..16 {
            let mut merged = Vec::with_capacity(items.len() + prev.len() / 2);
            merged.extend(items.iter().cloned());
            for pair in prev.chunks_exact(2) {
                let mut syms = Vec::with_capacity(pair[0].1.len() + pair[1].1.len());
                syms.extend_from_slice(&pair[0].1);
                syms.extend_from_slice(&pair[1].1);
                merged.push((pair[0].0.saturating_add(pair[1].0), syms));
            }
            merged.sort_by_key(|(w, _)| *w);
            prev = merged;
        }

        let num_syms = items.len();
        let take = 2 * num_syms - 2;
        let mut len_all = [0u8; 18];
        for (_, syms) in prev.iter().take(take) {
            for &s in syms {
                len_all[s] += 1;
            }
        }

        // Discard DUMMY; build canonical JPEG DHT table from real symbol lengths.
        let mut lengths = [0u8; 17];
        let mut counts = [0u8; 16];
        let mut symbols = Vec::with_capacity(active.len());

        for bits in 1..=16u8 {
            for sym in 0..17usize {
                if len_all[sym] == bits {
                    counts[usize::from(bits - 1)] += 1;
                    symbols.push(sym as u8);
                    lengths[sym] = bits;
                }
            }
        }

        let mut codes = [0u16; 17];
        let mut code: u32 = 0;
        let mut idx = 0usize;
        for bits in 1..=16usize {
            let cnt = usize::from(counts[bits - 1]);
            for _ in 0..cnt {
                let sym = usize::from(symbols[idx]);
                codes[sym] = code as u16;
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }

        Self {
            counts,
            symbols,
            codes,
            lengths,
        }
    }

    fn dht_payload_bytes(&self) -> usize {
        1 + 16 + self.symbols.len()
    }

    fn total_bits(&self, hist: &[u64; 17]) -> u64 {
        let mut bits = 0u64;
        for sym in 0..17usize {
            let cnt = hist[sym];
            if cnt > 0 {
                let extra = if sym == 16 { 0 } else { sym as u64 };
                bits += cnt * (u64::from(self.lengths[sym]) + extra);
            }
        }
        bits
    }
}

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            buf: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn write_bits(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.buf = (self.buf << count) | (u64::from(value) & ((1u64 << count) - 1));
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            let byte = ((self.buf >> self.bits) & 0xFF) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.write_bits((1u32 << pad) - 1, pad);
        }
        self.out
    }
}

#[inline(always)]
fn sample_diff(sample: u16, pred: i32) -> i32 {
    sample.wrapping_sub(pred as u16) as i16 as i32
}

/// Fused 1-pass histogram collection across all 6 strong SOF3 predictors `[1, 2, 4, 5, 6, 7]`
/// so the tile buffer is read from memory ONCE instead of 6 separate times.
const RACE_PREDICTORS: [u8; 6] = [1, 2, 4, 5, 6, 7];

#[inline(always)]
fn diff_category(diff: i32) -> usize {
    if diff == 0 {
        0
    } else if diff == -32768 {
        16
    } else if diff > 0 {
        (16 - (diff as u16).leading_zeros()) as usize
    } else {
        (16 - ((-diff) as u16).leading_zeros()) as usize
    }
}

fn collect_all_histograms(
    samples: &[u16],
    width: usize,
    height: usize,
    components: usize,
    precision: u8,
) -> [Vec<[u64; 17]>; 6] {
    let mut hists: [Vec<[u64; 17]>; 6] = std::array::from_fn(|_| vec![[0u64; 17]; components]);
    let init_pred = 1i32 << (precision - 1);
    let row_stride = width * components;

    // Row 0: all 6 predictors behave identically (init_pred at x=0, Ra for x>0).
    for x in 0..width {
        let px_base = x * components;
        for c in 0..components {
            let pred = if x == 0 {
                init_pred
            } else {
                i32::from(samples[px_base - components + c])
            };
            let ssss = diff_category(sample_diff(samples[px_base + c], pred));
            for h in &mut hists {
                h[c][ssss] += 1;
            }
        }
    }

    // Rows 1..height
    for y in 1..height {
        let row_base = y * row_stride;
        // x == 0: all 6 predictors use Rb.
        for c in 0..components {
            let pred = i32::from(samples[row_base - row_stride + c]);
            let ssss = diff_category(sample_diff(samples[row_base + c], pred));
            for h in &mut hists {
                h[c][ssss] += 1;
            }
        }
        // x >= 1: fused evaluation of P1, P2, P4, P5, P6, P7 from registers.
        for x in 1..width {
            let px_base = row_base + x * components;
            for c in 0..components {
                let s = samples[px_base + c];
                let ra = i32::from(samples[px_base - components + c]);
                let rb = i32::from(samples[px_base - row_stride + c]);
                let rc = i32::from(samples[px_base - row_stride - components + c]);

                let p4 = ra + rb - rc;
                let p5 = ra + ((rb - rc) >> 1);
                let p6 = rb + ((ra - rc) >> 1);
                let p7 = (ra + rb) >> 1;

                hists[0][c][diff_category(sample_diff(s, ra))] += 1;
                hists[1][c][diff_category(sample_diff(s, rb))] += 1;
                hists[2][c][diff_category(sample_diff(s, p4))] += 1;
                hists[3][c][diff_category(sample_diff(s, p5))] += 1;
                hists[4][c][diff_category(sample_diff(s, p6))] += 1;
                hists[5][c][diff_category(sample_diff(s, p7))] += 1;
            }
        }
    }
    hists
}

fn shannon_bits(hist: &[u64; 17]) -> f64 {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    let mut bits = tf * tf.log2();
    for (sym, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            let cf = cnt as f64;
            let extra = if sym == 16 { 0.0 } else { sym as f64 };
            bits += cf * extra - cf * cf.log2();
        }
    }
    bits
}

fn emit_sof3(
    samples: &[u16],
    width: usize,
    height: usize,
    components: usize,
    precision: u8,
    predictor: u8,
    tables: &[EncHuffTable],
    comp_table_map: &[usize],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() + 256);
    // SOI
    out.extend_from_slice(&[0xFF, SOI]);

    // SOF3
    let sof_len = (8 + 3 * components) as u16;
    out.extend_from_slice(&[0xFF, SOF3]);
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(precision);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.push(components as u8);
    for c in 0..components {
        out.push((c + 1) as u8);
        out.push(0x11); // H=1, V=1
        out.push(0x00); // Tq=0
    }

    // DHT (combine all tables in a single DHT segment to save 4 bytes per extra table)
    let dht_payload: usize = tables.iter().map(EncHuffTable::dht_payload_bytes).sum();
    let dht_len = (2 + dht_payload) as u16;
    out.extend_from_slice(&[0xFF, DHT]);
    out.extend_from_slice(&dht_len.to_be_bytes());
    for (th, tbl) in tables.iter().enumerate() {
        out.push(th as u8); // Tc=0, Th=th
        out.extend_from_slice(&tbl.counts);
        out.extend_from_slice(&tbl.symbols);
    }

    // SOS
    let sos_len = (6 + 2 * components) as u16;
    out.extend_from_slice(&[0xFF, SOS]);
    out.extend_from_slice(&sos_len.to_be_bytes());
    out.push(components as u8);
    for (c, &th) in comp_table_map.iter().enumerate() {
        out.push((c + 1) as u8);
        out.push((th as u8) << 4);
    }
    out.push(predictor);
    out.push(0x00); // Se=0
    out.push(0x00); // Ah=0, Al=0

    // Entropy-coded scan
    let init_pred = 1i32 << (precision - 1);
    let row_stride = width * components;
    let mut bw = BitWriter::with_capacity(samples.len());

    for y in 0..height {
        let row_base = y * row_stride;
        for x in 0..width {
            let px_base = row_base + x * components;
            for c in 0..components {
                let pred = if y == 0 && x == 0 {
                    init_pred
                } else if y == 0 {
                    i32::from(samples[px_base - components + c])
                } else if x == 0 {
                    i32::from(samples[px_base - row_stride + c])
                } else {
                    let ra = i32::from(samples[px_base - components + c]);
                    let rb = i32::from(samples[px_base - row_stride + c]);
                    let rc = i32::from(samples[px_base - row_stride - components + c]);
                    predict(predictor, ra, rb, rc)
                };
                let diff = sample_diff(samples[px_base + c], pred);
                let (ssss, extra) = encode_diff_parts(diff);
                let tbl = &tables[comp_table_map[c]];
                let s = usize::from(ssss);
                let code_len = u32::from(tbl.lengths[s]);
                let code = u32::from(tbl.codes[s]);
                if ssss > 0 && ssss < 16 {
                    let extra_bits = u32::from(ssss);
                    bw.write_bits((code << extra_bits) | u32::from(extra), code_len + extra_bits);
                } else {
                    bw.write_bits(code, code_len);
                }
            }
        }
    }

    out.extend_from_slice(&bw.finish());
    // EOI
    out.extend_from_slice(&[0xFF, EOI]);
    out
}

struct Sof3Plan {
    width: usize,
    height: usize,
    components: usize,
    predictor: u8,
    tables: Vec<EncHuffTable>,
    map: Vec<usize>,
    estimated_bytes: u64,
}

fn plan_optimal(
    samples: &[u16],
    width: usize,
    height: usize,
    components: usize,
    precision: u8,
) -> Result<Sof3Plan, Error> {
    if width == 0
        || height == 0
        || width > usize::from(u16::MAX)
        || height > usize::from(u16::MAX)
        || !(1..=4).contains(&components)
        || !(8..=16).contains(&precision)
    {
        return Err(Error::Invalid("invalid SOF3 encode parameters"));
    }
    if samples.len() != width * height * components {
        return Err(Error::Invalid("SOF3 encode sample length mismatch"));
    }

    // 1. Single fused pass computes exact category histograms for all 6 predictors.
    let all_hists = collect_all_histograms(samples, width, height, components, precision);

    // 2. Fast Shannon entropy pre-screening picks the top-2 predictors before Package-Merge.
    let mut scored: [(usize, f64); 6] = std::array::from_fn(|pi| {
        let mut combined = [0u64; 17];
        let mut split_bits = 0.0f64;
        for h in &all_hists[pi] {
            split_bits += shannon_bits(h);
            for s in 0..17 {
                combined[s] += h[s];
            }
        }
        let shared_bits = shannon_bits(&combined);
        let est = if components > 1 {
            shared_bits.min(split_bits + (components as f64 - 1.0) * 200.0)
        } else {
            shared_bits
        };
        (pi, est)
    });
    scored.sort_by(|a, b| a.1.total_cmp(&b.1));

    let mut best_cost = u64::MAX;
    let mut best_pred = 1u8;
    let mut best_tables: Vec<EncHuffTable> = Vec::new();
    let mut best_map: Vec<usize> = Vec::new();

    for &(pi, _) in scored.iter().take(2) {
        let pred = RACE_PREDICTORS[pi];
        let hists = &all_hists[pi];

        // Option A: one shared optimal Huffman table across all components.
        let mut combined = [0u64; 17];
        for h in hists {
            for s in 0..17 {
                combined[s] += h[s];
            }
        }
        let shared_tbl = EncHuffTable::from_histogram(&combined);
        let shared_cost =
            shared_tbl.total_bits(&combined).div_ceil(8) + shared_tbl.dht_payload_bytes() as u64;
        if shared_cost < best_cost {
            best_cost = shared_cost;
            best_pred = pred;
            best_tables = vec![shared_tbl];
            best_map = vec![0; components];
        }

        // Option B: dedicated optimal Huffman table per component (when `components > 1`).
        if components > 1 {
            let split_tables: Vec<EncHuffTable> =
                hists.iter().map(EncHuffTable::from_histogram).collect();
            let mut data_bits = 0u64;
            let mut dht_bytes = 0u64;
            for (tbl, h) in split_tables.iter().zip(hists) {
                data_bits += tbl.total_bits(h);
                dht_bytes += tbl.dht_payload_bytes() as u64;
            }
            let split_cost = data_bits.div_ceil(8) + dht_bytes;
            if split_cost < best_cost {
                best_cost = split_cost;
                best_pred = pred;
                best_tables = split_tables;
                best_map = (0..components).collect();
            }
        }
    }

    Ok(Sof3Plan {
        width,
        height,
        components,
        predictor: best_pred,
        tables: best_tables,
        map: best_map,
        estimated_bytes: best_cost,
    })
}

/// Encode `samples` with optimal predictor selection (P1/P2/P4/P5/P6/P7) and optimal
/// shared-vs-split canonical Huffman tables for the specified `(width, height, components, precision)`.
pub fn encode_optimal(
    samples: &[u16],
    width: usize,
    height: usize,
    components: usize,
    precision: u8,
) -> Result<Vec<u8>, Error> {
    let plan = plan_optimal(samples, width, height, components, precision)?;
    Ok(emit_sof3(
        samples,
        plan.width,
        plan.height,
        plan.components,
        precision,
        plan.predictor,
        &plan.tables,
        &plan.map,
    ))
}

/// Encode a DNG tile or strip (`tile_w × tile_h`, `samples_per_pixel`, `precision`) as
/// Lossless JPEG (SOF3), automatically choosing the best CFA/LinearRaw component layout
/// before emitting the bitstream once.
pub fn encode_dng_tile(
    samples: &[u16],
    tile_w: usize,
    tile_h: usize,
    samples_per_pixel: usize,
    precision: u8,
    is_cfa: bool,
) -> Result<Vec<u8>, Error> {
    if is_cfa && samples_per_pixel == 1 {
        let mut best: Option<Sof3Plan> = None;
        // Layout 1 (Adobe DNG 2x2 Bayer optimal): X = tile_w, Y = tile_h / 2, Nf = 2.
        if tile_w % 2 == 0 && tile_h >= 2 && tile_h % 2 == 0 && tile_w <= usize::from(u16::MAX) {
            best = Some(plan_optimal(samples, tile_w, tile_h / 2, 2, precision)?);
        }
        // Layout 2 (horizontal pairing): X = tile_w / 2, Y = tile_h, Nf = 2.
        if tile_w >= 2 && tile_w % 2 == 0 && tile_h <= usize::from(u16::MAX) {
            let cand = plan_optimal(samples, tile_w / 2, tile_h, 2, precision)?;
            if best.as_ref().is_none_or(|b| cand.estimated_bytes < b.estimated_bytes) {
                best = Some(cand);
            }
        }
        if let Some(plan) = best {
            return Ok(emit_sof3(
                samples,
                plan.width,
                plan.height,
                plan.components,
                precision,
                plan.predictor,
                &plan.tables,
                &plan.map,
            ));
        }
    }

    encode_optimal(samples, tile_w, tile_h, samples_per_pixel, precision)
}
