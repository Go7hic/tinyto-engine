use super::*;

#[derive(Clone, Copy)]
pub(super) struct BitReader<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) pos: usize,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(super) fn take(&mut self, width: u8) -> Result<u32, DecodeError> {
        let w = usize::from(width);
        if w == 0 {
            return Ok(0);
        }
        if w > 32 || self.pos + w > self.bytes.len() * 8 {
            return Err(DecodeError::Truncated);
        }
        let off = self.pos / 8;
        let shift = self.pos % 8;
        let tail = &self.bytes[off..];
        let mut buf = [0u8; 8];
        let take_bytes = ((shift + w).div_ceil(8)).min(tail.len());
        buf[..take_bytes].copy_from_slice(&tail[..take_bytes]);
        let word = u64::from_le_bytes(buf);
        self.pos += w;
        Ok(((word >> shift) & ((1u64 << w) - 1)) as u32)
    }

    pub(super) fn u32_dist(&mut self, choices: [(u32, u8); 4]) -> Result<u32, DecodeError> {
        let sel = self.take(2)? as usize;
        let (off, w) = choices[sel];
        self.take(w)?
            .checked_add(off)
            .ok_or(DecodeError::Invalid)
    }

    pub(super) fn enumeration(&mut self) -> Result<u32, DecodeError> {
        self.u32_dist([(0, 0), (1, 0), (2, 4), (18, 6)])
    }

    pub(super) fn u64_var(&mut self) -> Result<u64, DecodeError> {
        match self.take(2)? {
            0 => Ok(0),
            1 => Ok(1 + u64::from(self.take(4)?)),
            2 => Ok(17 + u64::from(self.take(8)?)),
            _ => {
                let mut v = u64::from(self.take(12)?);
                for shift in (12..=60).step_by(8) {
                    if self.take(1)? == 0 {
                        break;
                    }
                    v |= u64::from(self.take(if shift == 60 { 4 } else { 8 })?) << shift;
                }
                Ok(v)
            }
        }
    }

    pub(super) fn align(&mut self) -> Result<(), DecodeError> {
        let pad = (8 - (self.pos % 8)) % 8;
        if self.take(pad as u8)? != 0 {
            return Err(DecodeError::Invalid);
        }
        Ok(())
    }

    pub(super) fn remainder(&self) -> &'a [u8] {
        &self.bytes[self.pos / 8..]
    }
}

pub(super) fn read_varuint(bits: &mut BitReader<'_>) -> Result<usize, DecodeError> {
    if bits.take(1)? == 0 {
        return Ok(0);
    }
    let log = bits.take(3)? as u8;
    Ok((1usize << log) + bits.take(log)? as usize)
}

pub(super) fn read_prefix_decoder(
    bits: &mut BitReader<'_>,
    alphabet: usize,
    max_bits: u8,
) -> Result<PrefixDecoder, DecodeError> {
    if alphabet == 0 {
        return Err(DecodeError::Invalid);
    }
    if alphabet == 1 {
        return Ok(PrefixDecoder::Single(0));
    }
    let hskip = bits.take(2)? as usize;
    if hskip == 1 {
        let nsym = bits.take(2)? as usize + 1;
        let sym_bits = (alphabet - 1).ilog2() as u8 + 1;
        let mut syms = Vec::with_capacity(nsym);
        for _ in 0..nsym {
            let s = bits.take(sym_bits)? as usize;
            if s >= alphabet {
                return Err(DecodeError::Invalid);
            }
            syms.push(s);
        }
        if nsym == 1 {
            return Ok(PrefixDecoder::Single(syms[0] as u16));
        }
        let tree_select = if nsym == 4 { bits.take(1)? } else { 0 };
        let mut table = vec![(0u16, 0u8); alphabet];
        let codes: &[(u16, u8)] = match (nsym, tree_select) {
            (2, _) => &[(0, 1), (1, 1)],
            (3, _) => &[(0, 1), (1, 2), (3, 2)],
            (4, 0) => &[(0, 2), (2, 2), (1, 2), (3, 2)],
            (4, 1) => &[(0, 1), (1, 2), (3, 3), (7, 3)],
            _ => return Err(DecodeError::Invalid),
        };
        for (&s, &(code, len)) in syms.iter().zip(codes) {
            table[s] = (code, len);
        }
        return build_prefix_decoder_from_assigned(&table, max_bits);
    }
    pub(super) const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut code_lens = [0u8; 18];
    let mut space = 32i32;
    let mut non_zero = 0usize;
    let mut last_nonzero_sym = 0usize;
    for &sym in &ORDER[hskip..] {
        let l = read_len_code(bits)?;
        code_lens[sym] = l;
        if l != 0 {
            non_zero += 1;
            last_nonzero_sym = sym;
            space -= 32 >> l;
            if space <= 0 {
                break;
            }
        }
    }
    if non_zero == 0 || (non_zero > 1 && space != 0) {
        return Err(DecodeError::Invalid);
    }
    let cl_table = if non_zero == 1 {
        PrefixDecoder::Single(last_nonzero_sym as u16)
    } else {
        build_prefix_lookup(&code_lens, 5)?
    };
    let mut lens = vec![0u8; alphabet];
    let mut idx = 0usize;
    let mut prev_nonzero = 8u8;
    let mut repeat_zero = 0usize;
    let mut repeat_prev = 0usize;
    while idx < alphabet {
        let sym = decode_prefix_sym(bits, &cl_table)?;
        match sym {
            0..=15 => {
                lens[idx] = sym as u8;
                idx += 1;
                if sym != 0 {
                    prev_nonzero = sym as u8;
                }
                repeat_zero = 0;
                repeat_prev = 0;
            }
            16 => {
                let extra = bits.take(2)? as usize;
                let count = if repeat_prev == 0 {
                    3 + extra
                } else {
                    (repeat_prev - 2) * 4 + extra + 3 - repeat_prev
                };
                repeat_prev = if repeat_prev == 0 {
                    3 + extra
                } else {
                    (repeat_prev - 2) * 4 + extra + 3
                };
                for _ in 0..count {
                    if idx >= alphabet {
                        return Err(DecodeError::Invalid);
                    }
                    lens[idx] = prev_nonzero;
                    idx += 1;
                }
                repeat_zero = 0;
            }
            17 => {
                let extra = bits.take(3)? as usize;
                let count = if repeat_zero == 0 {
                    3 + extra
                } else {
                    (repeat_zero - 2) * 8 + extra + 3 - repeat_zero
                };
                repeat_zero = if repeat_zero == 0 {
                    3 + extra
                } else {
                    (repeat_zero - 2) * 8 + extra + 3
                };
                for _ in 0..count {
                    if idx >= alphabet {
                        return Err(DecodeError::Invalid);
                    }
                    lens[idx] = 0;
                    idx += 1;
                }
                repeat_prev = 0;
            }
            _ => return Err(DecodeError::Invalid),
        }
    }
    let mut nz_count = 0usize;
    let mut nz_sym = 0usize;
    for (s, &l) in lens.iter().enumerate() {
        if l != 0 {
            nz_count += 1;
            nz_sym = s;
        }
    }
    if nz_count == 0 {
        return Err(DecodeError::Invalid);
    }
    if nz_count == 1 {
        return Ok(PrefixDecoder::Single(nz_sym as u16));
    }
    let table: Vec<(u16, u8)> = lens.into_iter().map(|l| (0, l)).collect();
    let assigned = assign_canonical_prefix(&table);
    build_prefix_decoder_from_assigned(&assigned, max_bits)
}

pub(super) fn read_len_code(bits: &mut BitReader<'_>) -> Result<u8, DecodeError> {
    let b2 = bits.take(2)?;
    match b2 {
        0 => Ok(0),
        2 => Ok(3),
        1 => Ok(4),
        3 => {
            let b1 = bits.take(1)?;
            if b1 == 0 {
                Ok(2)
            } else {
                let b1b = bits.take(1)?;
                Ok(if b1b == 0 { 1 } else { 5 })
            }
        }
        _ => unreachable!(),
    }
}

pub(super) fn assign_canonical_prefix(table: &[(u16, u8)]) -> Vec<(u16, u8)> {
    let mut out = table.to_vec();
    let mut code = 0u32;
    for len in 1..=15u8 {
        for entry in &mut out {
            if entry.1 == len {
                entry.0 = (code as u16).reverse_bits() >> (16 - len);
                code += 1;
            }
        }
        code <<= 1;
    }
    out
}

pub(super) enum PrefixDecoder {
    Single(u16),
    Table {
        table: Vec<(u16, u8)>,
        max_bits: u8,
    },
}

pub(super) fn build_prefix_lookup(lens: &[u8], max_bits: u8) -> Result<PrefixDecoder, DecodeError> {
    let raw: Vec<(u16, u8)> = lens.iter().map(|&l| (0, l)).collect();
    let assigned = assign_canonical_prefix(&raw);
    build_prefix_decoder_from_assigned(&assigned, max_bits)
}

pub(super) fn build_prefix_decoder_from_assigned(
    assigned: &[(u16, u8)],
    max_bits: u8,
) -> Result<PrefixDecoder, DecodeError> {
    let max_l = assigned.iter().map(|&(_, l)| l).max().unwrap_or(0);
    if max_l == 0 {
        return Err(DecodeError::Invalid);
    }
    let width = max_l.min(max_bits);
    let mut table = vec![(0u16, 0u8); 1usize << width];
    for (sym, &(code, len)) in assigned.iter().enumerate() {
        if len == 0 {
            continue;
        }
        if len > width {
            return Err(DecodeError::Unsupported);
        }
        let step = 1usize << len;
        let mut slot = usize::from(code);
        while slot < table.len() {
            table[slot] = (sym as u16, len);
            slot += step;
        }
    }
    Ok(PrefixDecoder::Table {
        table,
        max_bits: width,
    })
}

pub(super) fn decode_prefix_sym(bits: &mut BitReader<'_>, dec: &PrefixDecoder) -> Result<usize, DecodeError> {
    match dec {
        PrefixDecoder::Single(sym) => Ok(usize::from(*sym)),
        PrefixDecoder::Table { table, max_bits } => {
            let avail = (bits.bytes.len() * 8).saturating_sub(bits.pos);
            let peek_bits = usize::from(*max_bits).min(avail);
            let saved = bits.pos;
            let v = bits.take(peek_bits as u8)? as usize;
            bits.pos = saved;
            let (sym, len) = table[v];
            if len == 0 || usize::from(len) > avail {
                return Err(DecodeError::Invalid);
            }
            bits.pos += usize::from(len);
            Ok(usize::from(sym))
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DecUint {
    pub(super) split_exp: u8,
    pub(super) msb: u8,
    pub(super) lsb: u8,
}

impl DecUint {
    pub(super) fn read(bits: &mut BitReader<'_>, log_alpha_size: u8) -> Result<Self, DecodeError> {
        let exp_bits = (usize::from(log_alpha_size) + 1).next_power_of_two().ilog2() as u8;
        let split_exp = bits.take(exp_bits)? as u8;
        if split_exp > log_alpha_size {
            return Err(DecodeError::Invalid);
        }
        if split_exp == 0 {
            return Ok(Self { split_exp: 0, msb: 0, lsb: 0 });
        }
        let msb_bits = (usize::from(split_exp) + 1).next_power_of_two().ilog2() as u8;
        let msb = bits.take(msb_bits)? as u8;
        if msb > split_exp {
            return Err(DecodeError::Invalid);
        }
        let rem = split_exp - msb;
        let lsb_bits = if rem == 0 {
            0
        } else {
            (usize::from(rem) + 1).next_power_of_two().ilog2() as u8
        };
        let lsb = if lsb_bits == 0 { 0 } else { bits.take(lsb_bits)? as u8 };
        if lsb > rem {
            return Err(DecodeError::Invalid);
        }
        Ok(Self { split_exp, msb, lsb })
    }

    pub(super) fn decode(&self, token: u32, bits: &mut BitReader<'_>) -> Result<u32, DecodeError> {
        let split = 1u32 << self.split_exp;
        if token < split {
            return Ok(token);
        }
        let extra_tok = token - split;
        let n = self.split_exp as u32 + (extra_tok >> (self.msb + self.lsb));
        if n >= 31 {
            return Err(DecodeError::Invalid);
        }
        let low = extra_tok & ((1u32 << self.lsb) - 1);
        let high = (extra_tok >> self.lsb) & ((1u32 << self.msb) - 1);
        let extra_bits = n.checked_sub(u32::from(self.msb + self.lsb)).ok_or(DecodeError::Invalid)?;
        let extra = if extra_bits > 0 { bits.take(extra_bits as u8)? } else { 0 };
        let val = (((1u32 << self.msb) | high) << (extra_bits + u32::from(self.lsb)))
            | (extra << self.lsb)
            | low;
        Ok(val)
    }
}

pub(super) fn read_ans_distribution(bits: &mut BitReader<'_>, alphabet: usize) -> Result<Vec<(u16, u16)>, DecodeError> {
    let mut freqs = vec![0u32; alphabet];
    if bits.take(1)? != 0 {
        let two = bits.take(1)? != 0;
        let s0 = read_varuint(bits)?;
        if s0 >= alphabet {
            return Err(DecodeError::Invalid);
        }
        if !two {
            freqs[s0] = ANS_TOTAL as u32;
        } else {
            let s1 = read_varuint(bits)?;
            if s1 >= alphabet {
                return Err(DecodeError::Invalid);
            }
            let f0 = bits.take(12)?;
            if f0 == 0 || f0 >= ANS_TOTAL as u32 {
                return Err(DecodeError::Invalid);
            }
            freqs[s0] = f0;
            freqs[s1] = ANS_TOTAL as u32 - f0;
        }
        return Ok(ans::slot_symbols(&freqs, alphabet));
    }
    if bits.take(1)? != 0 {
        let n = read_varuint(bits)? + 1;
        if n > alphabet {
            return Err(DecodeError::Invalid);
        }
        let base = (ANS_TOTAL / n) as u32;
        let rem = ANS_TOTAL % n;
        for i in 0..n {
            freqs[i] = base + u32::from(i < rem);
        }
        return Ok(ans::slot_symbols(&freqs, alphabet));
    }

    let mut len = 0u8;
    while len < 3 && bits.take(1)? != 0 {
        len += 1;
    }
    let shift = ((1u8 << len) + bits.take(len)? as u8)
        .checked_sub(1)
        .ok_or(DecodeError::Invalid)?;
    if shift > 13 {
        return Err(DecodeError::Invalid);
    }
    let n = read_varuint(bits)? + 3;
    if n > alphabet {
        return Err(DecodeError::Invalid);
    }

    let mut logs = vec![0u8; n];
    let mut i = 0usize;
    let mut omit_pos = 0usize;
    let mut omit_log = 0u8;
    while i < n {
        let code = decode_log_symbol(bits)?;
        if code == 13 {
            let run = read_varuint(bits)? + 4;
            if i == 0 || i + run > n {
                return Err(DecodeError::Invalid);
            }
            i += run;
        } else {
            logs[i] = code;
            if code > omit_log {
                omit_log = code;
                omit_pos = i;
            }
            i += 1;
        }
    }

    let mut sum = 0u32;
    for idx in 0..n {
        let l = logs[idx];
        if l == 0 || idx == omit_pos {
            continue;
        }
        let f = if l == 1 {
            1
        } else {
            let exp = l - 1;
            let mb = ans::Model::mantissa_bits(exp, shift);
            let m = bits.take(mb)?;
            (1u32 << exp) + (m << (exp - mb))
        };
        freqs[idx] = f;
        sum = sum.checked_add(f).ok_or(DecodeError::Invalid)?;
    }
    if sum >= ANS_TOTAL as u32 {
        return Err(DecodeError::Invalid);
    }
    freqs[omit_pos] = ANS_TOTAL as u32 - sum;
    Ok(ans::slot_symbols(&freqs, alphabet))
}

pub(super) fn decode_log_symbol(bits: &mut BitReader<'_>) -> Result<u8, DecodeError> {
    let b3 = bits.take(3)?;
    match b3 {
        0 => Ok(10),
        2 => Ok(7),
        4 => Ok(6),
        5 => Ok(8),
        6 => Ok(9),
        3 => {
            let b1 = bits.take(1)?;
            Ok(if b1 == 0 { 3 } else { 1 })
        }
        7 => {
            let b1 = bits.take(1)?;
            Ok(if b1 == 0 { 5 } else { 2 })
        }
        1 => {
            let b1 = bits.take(1)?;
            if b1 == 1 {
                return Ok(4);
            }
            let b1b = bits.take(1)?;
            if b1b == 1 {
                return Ok(0);
            }
            let b1c = bits.take(1)?;
            if b1c == 1 {
                return Ok(11);
            }
            let b1d = bits.take(1)?;
            Ok(if b1d == 0 { 12 } else { 13 })
        }
        _ => unreachable!(),
    }
}

pub(super) fn read_ma_tree(bits: &mut BitReader<'_>) -> Result<MaTree, DecodeError> {
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported); // LZ77 in MA tree
    }
    let simple_map = bits.take(1)? != 0;
    if !simple_map {
        return Err(DecodeError::Unsupported);
    }
    let map_bits = bits.take(2)? as u8;
    let mut map = [0usize; 6];
    let mut num_clusters = 1usize;
    if map_bits > 0 {
        for slot in &mut map {
            let c = bits.take(map_bits)? as usize;
            *slot = c;
            num_clusters = num_clusters.max(c + 1);
        }
    }
    let use_prefix = bits.take(1)? != 0;
    if !use_prefix {
        return Err(DecodeError::Unsupported);
    }
    let mut uints = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        uints.push(DecUint::read(bits, 15)?);
    }
    let mut alphabets = Vec::with_capacity(num_clusters);
    pub(super) const MAX_ALPHABET: usize = 4096;
    for _ in 0..num_clusters {
        let alpha = if bits.take(1)? == 0 {
            1
        } else {
            let b = bits.take(4)? as u8;
            (1usize << b) + bits.take(b)? as usize + 1
        };
        if alpha > MAX_ALPHABET {
            return Err(DecodeError::Invalid);
        }
        alphabets.push(alpha);
    }
    let mut decs = Vec::with_capacity(num_clusters);
    for &alpha in &alphabets {
        decs.push(read_prefix_decoder(bits, alpha, 15)?);
    }

    let read_val = |bits: &mut BitReader<'_>, ctx: usize| -> Result<u32, DecodeError> {
        let cl = map[ctx];
        let sym = decode_prefix_sym(bits, &decs[cl])? as u32;
        uints[cl].decode(sym, bits)
    };

    pub(super) const MAX_TREE_NODES: usize = 4095;
    let mut nodes = Vec::new();
    let mut expected = 1usize;
    let mut leaves = 0usize;
    let mut uses_weighted = false;
    while nodes.len() < expected {
        if expected > MAX_TREE_NODES || nodes.len() >= MAX_TREE_NODES {
            return Err(DecodeError::Invalid);
        }
        let kind = read_val(bits, 1)?;
        if kind == 0 {
            let pred_id = read_val(bits, 2)?;
            let offset = read_val(bits, 3)?;
            let exp = read_val(bits, 4)?;
            let mult = read_val(bits, 5)?;
            if offset != 0 || exp != 0 || mult != 0 {
                return Err(DecodeError::Unsupported);
            }
            let pred = RawPredictor::from_id(pred_id)?;
            if pred == RawPredictor::Weighted {
                uses_weighted = true;
            }
            nodes.push(MaNode::Leaf { pred, ctx: leaves });
            leaves += 1;
        } else {
            let prop = (kind - 1) as u8;
            if prop == 15 {
                uses_weighted = true;
            }
            let thresh = zigzag_decode(read_val(bits, 0)?);
            let high = expected;
            let low = expected + 1;
            expected += 2;
            nodes.push(MaNode::Split { prop, thresh, high, low });
        }
    }
    Ok(MaTree {
        nodes,
        num_leaves: leaves,
        uses_weighted,
    })
}

pub(super) fn read_modular_rct(bits: &mut BitReader<'_>) -> Result<RctMode, DecodeError> {
    let use_global = bits.take(1)?;
    let wp_default = bits.take(1)?;
    if use_global != 1 || wp_default != 1 {
        return Err(DecodeError::Unsupported);
    }
    let nb = bits.u32_dist([(0, 0), (1, 0), (2, 4), (18, 8)])?;
    match nb {
        0 => Ok(RctMode::Identity),
        1 => {
            let id = bits.take(2)?;
            match id {
                0 => {
                    let first = bits.u32_dist([(0, 3), (8, 6), (72, 10), (1096, 13)])?;
                    if first != 0 {
                        return Err(DecodeError::Unsupported);
                    }
                    let kind = bits.u32_dist([(6, 0), (0, 2), (2, 4), (10, 6)])?;
                    match kind {
                        6 => Ok(RctMode::YCoCg),
                        10 => Ok(RctMode::SubtractGreen),
                        _ => Err(DecodeError::Unsupported),
                    }
                }
                2 => {
                    let num_sq = bits.u32_dist([(0, 0), (1, 4), (9, 6), (41, 8)])?;
                    if num_sq != 2 {
                        return Err(DecodeError::Unsupported);
                    }
                    // Step 0: horizontal=1, in_place=1, begin_c=0, num_c=1.
                    let h0 = bits.take(1)?;
                    let ip0 = bits.take(1)?;
                    let bc0 = bits.u32_dist([(0, 3), (8, 6), (72, 10), (1096, 13)])?;
                    let nc0 = bits.u32_dist([(1, 0), (2, 0), (3, 0), (4, 4)])?;
                    // Step 1: horizontal=0, in_place=1, begin_c=0, num_c=2.
                    let h1 = bits.take(1)?;
                    let ip1 = bits.take(1)?;
                    let bc1 = bits.u32_dist([(0, 3), (8, 6), (72, 10), (1096, 13)])?;
                    let nc1 = bits.u32_dist([(1, 0), (2, 0), (3, 0), (4, 4)])?;
                    if (h0, ip0, bc0, nc0, h1, ip1, bc1, nc1) != (1, 1, 0, 1, 0, 1, 0, 2) {
                        return Err(DecodeError::Unsupported);
                    }
                    Ok(RctMode::BayerSqueeze)
                }
                _ => Err(DecodeError::Unsupported),
            }
        }
        _ => Err(DecodeError::Unsupported),
    }
}

/// Decode an 8..=16-bit 1-channel or 3-channel lossless JXL Modular bare codestream
/// (produced by [`encode_lossless_u16`]).
pub fn decode_lossless_u16(input: &[u8]) -> Result<RawRaster, DecodeError> {
    let mut bits = BitReader::new(input);
    if bits.take(16)? != 0x0aff {
        return Err(DecodeError::Invalid);
    }
    let small = bits.take(1)? != 0;
    let read_dim = |b: &mut BitReader<'_>| -> Result<usize, DecodeError> {
        if small {
            Ok(8 * (b.take(5)? as usize + 1))
        } else {
            let sel = b.take(2)? as usize;
            Ok(b.take([9, 13, 18, 30][sel])? as usize + 1)
        }
    };
    let height = read_dim(&mut bits)?;
    let ratio = bits.take(3)?;
    if ratio != 0 {
        return Err(DecodeError::Unsupported);
    }
    let width = read_dim(&mut bits)?;
    if width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS {
        return Err(DecodeError::Dimensions);
    }
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(1)? != 0 || bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let bits_per_sample = match bits.take(2)? {
        0 => 8u8,
        1 => 10u8,
        2 => 12u8,
        3 => (bits.take(6)? + 1) as u8,
        _ => unreachable!(),
    };
    if bits_per_sample > 16 {
        return Err(DecodeError::Unsupported);
    }
    let _mod16 = bits.take(1)?;
    if bits.take(2)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let channels = if bits.take(1)? != 0 {
        3usize
    } else {
        if bits.take(1)? != 0 {
            return Err(DecodeError::Unsupported);
        }
        let cs = bits.enumeration()?;
        let _wp = bits.enumeration()?;
        let ch = match cs {
            0 => {
                let _prim = bits.enumeration()?;
                3usize
            }
            1 => 1usize,
            _ => return Err(DecodeError::Unsupported),
        };
        if bits.take(1)? != 0 {
            return Err(DecodeError::Unsupported);
        }
        let _tf = bits.enumeration()?;
        let _ri = bits.enumeration()?;
        ch
    };
    if bits.take(2)? != 0 || bits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    bits.align()?;

    // Frame header.
    if bits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(2)? != 0 || bits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    if bits.u64_var()? != 0 || bits.take(1)? != 0 || bits.take(2)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let group_size = 128usize << bits.take(2)?;
    if bits.take(2)? != 0 || bits.take(1)? != 0 || bits.take(2)? != 0 || bits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(2)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    if bits.take(1)? != 0
        || bits.take(1)? != 0
        || bits.take(2)? != 0
        || bits.take(2)? != 0
        || bits.take(2)? != 0
        || bits.take(1)? != 0
    {
        return Err(DecodeError::Unsupported);
    }
    bits.align()?;

    // TOC.
    let gx_cnt = width.div_ceil(group_size);
    let gy_cnt = height.div_ceil(group_size);
    let num_groups = gx_cnt * gy_cnt;
    let lf_side = 8 * group_size;
    let lf_groups = width.div_ceil(lf_side) * height.div_ceil(lf_side);
    let toc_entries = if num_groups == 1 { 1 } else { num_groups + lf_groups + 2 };
    let mut sizes = Vec::with_capacity(toc_entries);
    for _ in 0..toc_entries {
        let sz = bits.u32_dist([(0, 10), (1024, 14), (17_408, 22), (4_211_712, 30)])? as usize;
        sizes.push(sz);
    }
    bits.align()?;

    let mut rem = bits.remainder();
    let mut sections = Vec::with_capacity(toc_entries);
    for sz in sizes {
        let (sec, tail) = rem.split_at_checked(sz).ok_or(DecodeError::Truncated)?;
        sections.push(sec);
        rem = tail;
    }

    // Parse global section.
    let mut gbits = BitReader::new(sections[0]);
    if gbits.take(1)? != 1 || gbits.take(1)? != 1 {
        return Err(DecodeError::Unsupported);
    }
    let tree = read_ma_tree(&mut gbits)?;
    if gbits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let mut ctx_map = vec![0usize; tree.num_leaves];
    let mut num_clusters = 1usize;
    if tree.num_leaves > 1 {
        if gbits.take(1)? != 1 {
            return Err(DecodeError::Unsupported);
        }
        let mb = gbits.take(2)? as u8;
        if mb > 0 {
            for slot in &mut ctx_map {
                let cl = gbits.take(mb)? as usize;
                *slot = cl;
                num_clusters = num_clusters.max(cl + 1);
            }
        }
    }
    if gbits.take(1)? != 0 {
        return Err(DecodeError::Unsupported);
    }
    let log_alpha_size = gbits.take(2)? as u8 + 5;
    let alphabet = 1usize << log_alpha_size;
    let mut uints = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        uints.push(DecUint::read(&mut gbits, log_alpha_size)?);
    }
    let mut ans_tables = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        ans_tables.push(read_ans_distribution(&mut gbits, alphabet)?);
    }
    let rct = read_modular_rct(&mut gbits)?;

    // Decode each group.
    let (coded_channels, plane_w, plane_h) = if rct == RctMode::BayerSqueeze {
        if channels != 1 || num_groups != 1 || width % 2 != 0 || height % 2 != 0 {
            return Err(DecodeError::Unsupported);
        }
        (4usize, width / 2, height / 2)
    } else {
        (channels, width, height)
    };
    let plane_len = plane_w
        .checked_mul(plane_h)
        .ok_or(DecodeError::Dimensions)?;
    let mut planes = Vec::with_capacity(coded_channels);
    for _ in 0..coded_channels {
        let mut p = Vec::new();
        p.try_reserve_exact(plane_len)
            .map_err(|_| DecodeError::Dimensions)?;
        p.resize(plane_len, 0i32);
        planes.push(p);
    }
    let group_start_idx = if num_groups == 1 { 0 } else { lf_groups + 2 };
    let ans_freqs: Vec<Vec<u32>> = ans_tables
        .iter()
        .map(|tbl| {
            let mut f = vec![0u32; alphabet];
            for &(sym, _) in tbl {
                f[usize::from(sym)] += 1;
            }
            f
        })
        .collect();

    for g_idx in 0..num_groups {
        let gx = (g_idx % gx_cnt) * group_size;
        let gy = (g_idx / gx_cnt) * group_size;
        let gw = group_size.min(plane_w - gx);
        let gh = group_size.min(plane_h - gy);

        let mut dbits = if num_groups == 1 {
            gbits
        } else {
            let mut b = BitReader::new(sections[group_start_idx + g_idx]);
            let _ = read_modular_rct(&mut b)?;
            b
        };

        let mut state = dbits.take(16)? | (dbits.take(16)? << 16);
        let mut sub_plane = vec![0i32; gw * gh];
        let mut ch0_sub: Vec<i32> = Vec::new();
        let mut ch0_err: Vec<i32> = Vec::new();
        for c in 0..coded_channels {
            let mut wp = tree.uses_weighted.then(|| Weighted32::new(gw));
            for r in 0..gh {
                for col in 0..gw {
                    let at = r * gw + col;
                    let (cv, ce) = if c > 0 && !ch0_sub.is_empty() {
                        (ch0_sub[at], ch0_err[at])
                    } else {
                        (0, 0)
                    };
                    let (pctx, est) = sample_neighbors(&sub_plane, gw, col, r, c, wp.as_ref(), cv, ce);
                    let (pred, leaf_ctx) = tree.eval(pctx);
                    let cl = ctx_map[leaf_ctx];
                    let table = &ans_tables[cl];
                    let freqs = &ans_freqs[cl];
                    let uint = uints[cl];

                    let slot = (state & ((1 << ANS_PRECISION) - 1)) as usize;
                    let (sym, offset) = table[slot];
                    let freq = freqs[usize::from(sym)];
                    state = (state >> ANS_PRECISION) * freq + u32::from(offset);
                    if state < (1 << 16) {
                        state = (state << 16) | dbits.take(16)?;
                    }
                    let u = uint.decode(u32::from(sym), &mut dbits)?;
                    let delta = zigzag_decode(u);
                    let val = pctx.predict(pred) + delta;
                    sub_plane[at] = val;
                    if let (Some(w), Some(e)) = (&mut wp, est) {
                        w.update(col, val, &e);
                    }
                }
                if let Some(w) = &mut wp {
                    w.end_row();
                }
            }
            if c == 0 && coded_channels > 1 {
                ch0_sub = sub_plane.clone();
                ch0_err = compute_ref_grad_residuals(&sub_plane, gw, gh);
            }
            for r in 0..gh {
                let dst = (gy + r) * plane_w + gx;
                let src = r * gw;
                planes[c][dst..dst + gw].copy_from_slice(&sub_plane[src..src + gw]);
            }
        }
        if state != ANS_SIGNATURE {
            return Err(DecodeError::Invalid);
        }
    }

    // Undo RCT / Squeeze and pack to u16.
    let area = width * height;
    let samples = if rct == RctMode::BayerSqueeze {
        bayer_squeeze_inverse(&planes, width, height)
    } else if channels == 1 {
        planes[0].iter().map(|&v| v as u16).collect()
    } else {
        let mut out = Vec::with_capacity(area * channels);
        for i in 0..area {
            let a = planes[0][i];
            let b = planes[1][i];
            let c = planes[2][i];
            let [r, g, b_out] = match rct {
                RctMode::Identity => [a, b, c],
                RctMode::YCoCg => {
                    let mid = a - (c >> 1);
                    let blue = mid - (b >> 1);
                    [blue + b, mid + c, blue]
                }
                RctMode::SubtractGreen => [c + a, a, b + a],
                RctMode::BayerSqueeze => unreachable!(),
            };
            out.push(r as u16);
            out.push(g as u16);
            out.push(b_out as u16);
        }
        out
    };

    Ok(RawRaster {
        width: width as u32,
        height: height as u32,
        channels: channels as u8,
        bits_per_sample,
        samples,
    })
}

