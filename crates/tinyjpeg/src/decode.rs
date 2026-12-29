//! Huffman entropy decoding for sequential and progressive DCT scans.

use super::{
    file::{next_marker, Scan},
    transform::ZIGZAG,
    Block, Component, Jpeg, ReadError,
};

type Result<T> = std::result::Result<T, ReadError>;

const LOOKAHEAD_BITS: usize = 10;
const LOOKAHEAD_SIZE: usize = 1 << LOOKAHEAD_BITS;

pub(super) struct Huffman {
    lookahead: [u16; LOOKAHEAD_SIZE],
    first_code: [u32; 16],
    first_symbol: [usize; 16],
    counts: [u8; 16],
    symbols: Vec<u8>,
}

impl Huffman {
    pub(super) fn new(counts: &[u8; 16], symbols: &[u8]) -> Result<Self> {
        if symbols.is_empty() || symbols.len() > 256 {
            return Err(ReadError::Invalid("Huffman symbol count"));
        }
        let mut seen = [false; 256];
        for &symbol in symbols {
            if std::mem::replace(&mut seen[symbol as usize], true) {
                return Err(ReadError::Invalid("duplicate Huffman symbol"));
            }
        }
        let mut table = Self {
            lookahead: [0; LOOKAHEAD_SIZE],
            first_code: [0; 16],
            first_symbol: [0; 16],
            counts: *counts,
            symbols: symbols.to_vec(),
        };
        let (mut code, mut at) = (0u32, 0);
        for (index, &count) in counts.iter().enumerate() {
            let length = index + 1;
            let end = code + u32::from(count);
            // JPEG reserves the all-ones code for scan padding.
            if end >= 1 << length {
                return Err(ReadError::Invalid("oversubscribed Huffman tree"));
            }
            table.first_code[index] = code;
            table.first_symbol[index] = at;
            if length <= LOOKAHEAD_BITS {
                for (i, c) in (code..end).enumerate() {
                    let start = (c as usize) << (LOOKAHEAD_BITS - length);
                    table.lookahead[start..start + (1 << (LOOKAHEAD_BITS - length))]
                        .fill((length as u16) << 8 | u16::from(symbols[at + i]));
                }
            }
            at += count as usize;
            code = end << 1;
        }
        Ok(table)
    }

    #[inline(always)]
    fn symbol(&self, bits: &mut Bits<'_>) -> Result<u8> {
        let mut code = 0;
        let mut first_length = 0;
        if bits.fill(LOOKAHEAD_BITS as u8) {
            let prefix = bits.peek(LOOKAHEAD_BITS as u8);
            let entry = self.lookahead[prefix as usize];
            if entry != 0 {
                bits.width -= (entry >> 8) as u8;
                return Ok(entry as u8);
            }
            code = prefix;
            bits.width -= LOOKAHEAD_BITS as u8;
            first_length = LOOKAHEAD_BITS;
        }
        for i in first_length..16 {
            code = (code << 1) | bits.read(1)?;
            let start = self.first_code[i];
            if code >= start && code - start < u32::from(self.counts[i]) {
                return Ok(self.symbols[self.first_symbol[i] + (code - start) as usize]);
            }
        }
        Err(ReadError::Invalid("Huffman code"))
    }
}

struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
    word: u64,
    width: u8,
}

impl Bits<'_> {
    #[inline(always)]
    fn fill(&mut self, needed: u8) -> bool {
        if self.width >= needed {
            return true;
        }
        if let Some(chunk) = self.bytes.get(self.at..self.at + 8) {
            let raw = u64::from_be_bytes(chunk.try_into().unwrap());
            // SWAR check: any byte equal to 0xFF becomes 0x00 under bitwise NOT.
            let inv = !raw;
            if (inv.wrapping_sub(0x0101_0101_0101_0101) & !inv & 0x8080_8080_8080_8080) == 0 {
                // Keep width <= 63 so shifts by (width - count) never overflow u64.
                let take_bytes = ((63 - self.width) >> 3) as usize;
                let take_bits = (take_bytes as u8) << 3;
                self.word = (self.word << take_bits) | (raw >> (64 - take_bits));
                self.width += take_bits;
                self.at += take_bytes;
                return true;
            }
        }
        self.fill_slow(needed)
    }

    #[cold]
    #[inline(never)]
    fn fill_slow(&mut self, needed: u8) -> bool {
        while self.width < needed {
            let Some(&byte) = self.bytes.get(self.at) else {
                return false;
            };
            if byte == 0xff {
                if self.bytes.get(self.at + 1) != Some(&0) {
                    return false;
                }
                self.at += 1;
            }
            self.at += 1;
            self.word = (self.word << 8) | u64::from(byte);
            self.width += 8;
        }
        true
    }

    #[inline(always)]
    fn peek(&self, count: u8) -> u32 {
        if count == 0 {
            return 0;
        }
        ((self.word >> (self.width - count)) & ((1u64 << count) - 1)) as u32
    }

    #[inline(always)]
    fn read(&mut self, count: u8) -> Result<u32> {
        if count == 0 {
            return Ok(0);
        }
        if !self.fill(count) {
            return Err(ReadError::Invalid("truncated entropy data"));
        }
        let result = self.peek(count);
        self.width -= count;
        Ok(result)
    }

    #[inline(always)]
    fn amplitude(&mut self, count: u8) -> Result<i32> {
        if count == 0 {
            return Ok(0);
        }
        let bits = self.read(count)? as i32;
        Ok(if bits < 1 << (count - 1) {
            bits - ((1 << count) - 1)
        } else {
            bits
        })
    }

    fn boundary(&mut self) -> Result<()> {
        if self.width > 7 || self.peek(self.width) != (1 << self.width) - 1 {
            return Err(ReadError::Invalid("entropy padding"));
        }
        self.width = 0;
        self.word = 0;
        if self.bytes.get(self.at) != Some(&0xff) || self.bytes.get(self.at + 1) == Some(&0) {
            return Err(ReadError::Invalid("missing entropy marker"));
        }
        Ok(())
    }
}

pub(super) fn scan(
    input: &[u8],
    at: usize,
    frame: &mut Jpeg<'_>,
    scan: &Scan,
    tables: &[Option<Huffman>; 8],
    restart: usize,
) -> Result<usize> {
    let grid = frame.grid(scan);
    let progressive = frame.is_progressive();
    let mut bits = Bits {
        bytes: input,
        at,
        word: 0,
        width: 0,
    };
    if progressive && scan.first != 0 {
        let sel = scan.selectors[0];
        read_progressive_ac(
            &mut bits,
            table(tables, sel.ac)?,
            &mut frame.components[sel.component],
            scan,
            restart,
        )?;
        bits.boundary()?;
        return Ok(bits.at);
    }
    let mut dc = [0i32; 4];
    let mut next_restart = 0;
    for unit in 0..grid.columns * grid.rows {
        if restart != 0 && unit != 0 && unit % restart == 0 {
            read_restart(&mut bits, &mut next_restart)?;
            dc.fill(0);
        }
        for &sel in &scan.selectors {
            let component = &mut frame.components[sel.component];
            for index in grid.blocks(component, unit) {
                let block = &mut component.blocks[index];
                if !progressive {
                    read_dc(
                        &mut bits,
                        table(tables, sel.dc)?,
                        &mut dc[sel.component],
                        0,
                        &mut block[0],
                    )?;
                    sequential_ac(&mut bits, table(tables, sel.ac)?, block)?;
                } else if scan.high == 0 {
                    read_dc(
                        &mut bits,
                        table(tables, sel.dc)?,
                        &mut dc[sel.component],
                        scan.low,
                        &mut block[0],
                    )?;
                } else {
                    block[0] |= (bits.read(1)? as i16) << scan.low;
                }
            }
        }
    }
    bits.boundary()?;
    Ok(bits.at)
}

pub(super) fn verify_scan(
    input: &[u8],
    at: usize,
    reference: &Jpeg<'_>,
    scan: &Scan,
    tables: &[Option<Huffman>; 8],
    restart: usize,
) -> Result<usize> {
    let mut bits = Bits {
        bytes: input,
        at,
        word: 0,
        width: 0,
    };
    if reference.is_progressive() && scan.first != 0 {
        let sel = scan.selectors[0];
        verify_progressive_ac(
            &mut bits,
            table(tables, sel.ac)?,
            &reference.components[sel.component],
            scan,
            restart,
        )?;
    } else {
        let grid = reference.grid(scan);
        let mut dc = [0; 4];
        let mut next_restart = 0;
        for unit in 0..grid.columns * grid.rows {
            if restart != 0 && unit != 0 && unit % restart == 0 {
                read_restart(&mut bits, &mut next_restart)?;
                dc.fill(0);
            }
            for sel in &scan.selectors {
                let component = &reference.components[sel.component];
                for index in grid.blocks(component, unit) {
                    let expected = &component.blocks[index];
                    let visible = !grid.interleaved
                        || (index / component.stride < component.rows
                            && index % component.stride < component.columns);
                    let matches = if !reference.is_progressive() {
                        let mut actual = [0; 64];
                        read_dc(
                            &mut bits,
                            table(tables, sel.dc)?,
                            &mut dc[sel.component],
                            0,
                            &mut actual[0],
                        )?;
                        sequential_ac(&mut bits, table(tables, sel.ac)?, &mut actual)?;
                        !visible || actual == *expected
                    } else if scan.high == 0 {
                        let mut actual = 0;
                        read_dc(
                            &mut bits,
                            table(tables, sel.dc)?,
                            &mut dc[sel.component],
                            scan.low,
                            &mut actual,
                        )?;
                        !visible || actual == (expected[0] >> scan.low) << scan.low
                    } else {
                        let bit = bits.read(1)? as i16;
                        !visible || bit == (expected[0] >> scan.low) & 1
                    };
                    if !matches {
                        return Err(ReadError::Invalid(
                            "recompressed DC or sequential block differs",
                        ));
                    }
                }
            }
        }
    }
    bits.boundary()?;
    Ok(bits.at)
}

fn verify_progressive_ac(
    bits: &mut Bits<'_>,
    table: &Huffman,
    component: &Component,
    scan: &Scan,
    restart: usize,
) -> Result<()> {
    let mut state = AcScanState::new(restart);
    let band = Refinement::new(scan);
    for (expected, mask) in component.blocks_with_ac_masks() {
        state.begin_block(bits, restart)?;
        let active = mask & band.mask;
        let mut actual = [0; 64];
        let mut actual_mask = 0;
        if scan.high == 0 {
            ac_first(
                bits,
                table,
                &mut actual,
                &mut actual_mask,
                scan,
                &mut state.eob,
            )?;
        } else {
            for_coefficients(active, |k| {
                let value = ac_approximation(expected[ZIGZAG[k]], scan.high);
                actual[ZIGZAG[k]] = value;
                actual_mask |= u64::from(value != 0) << k;
            });
            ac_refine(
                bits,
                table,
                &mut actual,
                &mut actual_mask,
                &band,
                &mut state.eob,
            )?;
        }
        let mut matches = actual_mask & !active == 0;
        for_coefficients(active, |k| {
            let i = ZIGZAG[k];
            matches &= actual[i] == ac_approximation(expected[i], scan.low);
        });
        if !matches {
            return Err(ReadError::Invalid("recompressed AC block differs"));
        }
    }
    state.finish()
}

#[inline]
fn for_coefficients(mut mask: u64, mut check: impl FnMut(usize)) {
    while mask != 0 {
        check(mask.trailing_zeros() as usize);
        mask &= mask - 1;
    }
}

#[inline]
fn ac_approximation(value: i16, low: u8) -> i16 {
    let magnitude = ((value.unsigned_abs() >> low) << low) as i16;
    if value < 0 {
        magnitude.wrapping_neg()
    } else {
        magnitude
    }
}

fn read_restart(bits: &mut Bits<'_>, next: &mut u8) -> Result<()> {
    bits.boundary()?;
    if next_marker(bits.bytes, &mut bits.at)? != 0xd0 + *next {
        return Err(ReadError::Invalid("restart marker sequence"));
    }
    *next = (*next + 1) & 7;
    Ok(())
}

fn read_progressive_ac(
    bits: &mut Bits<'_>,
    table: &Huffman,
    component: &mut Component,
    scan: &Scan,
    restart: usize,
) -> Result<()> {
    let mut state = AcScanState::new(restart);
    let band = Refinement::new(scan);
    let rows = component
        .blocks
        .chunks_exact_mut(component.stride)
        .zip(component.ac_masks.chunks_exact_mut(component.stride));
    for (blocks, masks) in rows.take(component.rows) {
        for (block, mask) in blocks[..component.columns].iter_mut().zip(masks) {
            state.begin_block(bits, restart)?;
            if scan.high == 0 {
                ac_first(bits, table, block, mask, scan, &mut state.eob)?;
            } else {
                ac_refine(bits, table, block, mask, &band, &mut state.eob)?;
            }
        }
    }
    state.finish()
}

struct AcScanState {
    eob: u32,
    next_restart: u8,
    remaining: usize,
}

impl AcScanState {
    fn new(restart: usize) -> Self {
        Self {
            eob: 0,
            next_restart: 0,
            remaining: restart,
        }
    }

    #[inline]
    fn begin_block(&mut self, bits: &mut Bits<'_>, restart: usize) -> Result<()> {
        if restart != 0 {
            if self.remaining == 0 {
                if self.eob != 0 {
                    return Err(ReadError::Invalid("EOB run crosses restart"));
                }
                read_restart(bits, &mut self.next_restart)?;
                self.remaining = restart;
            }
            self.remaining -= 1;
        }
        Ok(())
    }

    fn finish(&self) -> Result<()> {
        if self.eob != 0 {
            return Err(ReadError::Invalid("EOB run exceeds scan"));
        }
        Ok(())
    }
}

struct Refinement {
    mask: u64,
    first: usize,
    last: usize,
    plane: i16,
}

impl Refinement {
    fn new(scan: &Scan) -> Self {
        Self {
            mask: scan.ac_band(),
            first: scan.first,
            last: scan.last,
            plane: 1i16 << scan.low,
        }
    }
}

fn table(tables: &[Option<Huffman>; 8], index: usize) -> Result<&Huffman> {
    tables[index]
        .as_ref()
        .ok_or(ReadError::Invalid("missing Huffman table"))
}

fn checked(value: i32) -> Result<i16> {
    i16::try_from(value).map_err(|_| ReadError::Invalid("coefficient overflow"))
}

fn read_dc(
    bits: &mut Bits<'_>,
    table: &Huffman,
    predictor: &mut i32,
    low: u8,
    coefficient: &mut i16,
) -> Result<()> {
    let width = table.symbol(bits)?;
    if width > 11 {
        return Err(ReadError::Invalid("DC category"));
    }
    *predictor += bits.amplitude(width)?;
    *coefficient = checked(*predictor * (1 << low))?;
    Ok(())
}

fn sequential_ac(bits: &mut Bits<'_>, table: &Huffman, block: &mut Block) -> Result<()> {
    let mut k = 1;
    while k < 64 {
        let symbol = table.symbol(bits)?;
        if symbol == 0 {
            break;
        }
        if symbol == 0xf0 {
            k += 16;
            if k > 64 {
                return Err(ReadError::Invalid("AC zero run"));
            }
            continue;
        }
        let width = symbol & 15;
        k += usize::from(symbol >> 4);
        if k >= 64 || !(1..=10).contains(&width) {
            return Err(ReadError::Invalid("AC symbol"));
        }
        block[ZIGZAG[k]] = bits.amplitude(width)? as i16;
        k += 1;
    }
    Ok(())
}

fn ac_first(
    bits: &mut Bits<'_>,
    table: &Huffman,
    block: &mut Block,
    mask: &mut u64,
    scan: &Scan,
    eob: &mut u32,
) -> Result<()> {
    if *eob != 0 {
        *eob -= 1;
        return Ok(());
    }
    let mut k = scan.first;
    while k <= scan.last {
        let symbol = table.symbol(bits)?;
        let (run, width) = (symbol >> 4, symbol & 15);
        if width == 0 {
            if run != 15 {
                *eob = (1 << run) + bits.read(run)? - 1;
                return Ok(());
            }
            k += 16;
            if k > scan.last + 1 {
                return Err(ReadError::Invalid("progressive zero run"));
            }
            continue;
        }
        k += usize::from(run);
        if k > scan.last || width > 10 {
            return Err(ReadError::Invalid("progressive AC symbol"));
        }
        block[ZIGZAG[k]] = checked(bits.amplitude(width)? * (1 << scan.low))?;
        *mask |= 1 << k;
        k += 1;
    }
    Ok(())
}

fn refine(bits: &mut Bits<'_>, value: &mut i16, plane: i16) -> Result<()> {
    if bits.read(1)? != 0 && value.unsigned_abs() & plane as u16 == 0 {
        let value32 = i32::from(*value);
        *value = checked(
            value32
                + if value32 > 0 {
                    i32::from(plane)
                } else {
                    -i32::from(plane)
                },
        )?;
    }
    Ok(())
}

fn ac_refine(
    bits: &mut Bits<'_>,
    table: &Huffman,
    block: &mut Block,
    mask: &mut u64,
    band: &Refinement,
    eob: &mut u32,
) -> Result<()> {
    let mut known = *mask & band.mask;
    let mut k = band.first;
    if *eob == 0 {
        while k <= band.last {
            let symbol = table.symbol(bits)?;
            let (run, width) = (symbol >> 4, symbol & 15);
            let (mut zeros, new) = match width {
                0 if run == 15 => (16, None),
                0 => {
                    *eob = (1 << run) + bits.read(run)?;
                    break;
                }
                1 => (
                    run,
                    Some(if bits.read(1)? == 0 {
                        -band.plane
                    } else {
                        band.plane
                    }),
                ),
                _ => return Err(ReadError::Invalid("AC refinement symbol")),
            };
            // A ZRL stops after its 16th zero. A new coefficient also
            // consumes correction bits up to the next zero position.
            while known != 0 {
                let at = known.trailing_zeros() as usize;
                let gap = at - k;
                if gap > usize::from(zeros) || (gap == usize::from(zeros) && new.is_none()) {
                    break;
                }
                refine(bits, &mut block[ZIGZAG[at]], band.plane)?;
                zeros -= gap as u8;
                k = at + 1;
                known &= known - 1;
            }
            k += usize::from(zeros);
            if k > band.last + 1 {
                return Err(ReadError::Invalid("AC refinement zero run"));
            }
            if let Some(new) = new {
                if k > band.last {
                    return Err(ReadError::Invalid("AC refinement outside band"));
                }
                block[ZIGZAG[k]] = new;
                *mask |= 1 << k;
                k += 1;
            }
        }
    }
    if *eob != 0 {
        while known != 0 {
            let at = known.trailing_zeros() as usize;
            refine(bits, &mut block[ZIGZAG[at]], band.plane)?;
            known &= known - 1;
        }
        *eob -= 1;
    }
    Ok(())
}
