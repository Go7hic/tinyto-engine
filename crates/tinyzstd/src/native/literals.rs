//! Literal sections with raw, run-length, or Huffman coding.

use super::fse;

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn encode(input: &[u8]) -> (Vec<u8>, Option<Huffman>) {
    encode_with_previous(input, None)
}

/// Encodes literals, pre-checking `previous` Huffman reuse directly from the 256-entry
/// histogram so we only build & pack the winning literal coding once.
pub(super) fn encode_with_previous(
    input: &[u8],
    previous: Option<&Huffman>,
) -> (Vec<u8>, Option<Huffman>) {
    if input.len() < 32 {
        let run = input.len() > 1 && input.iter().all(|&byte| byte == input[0]);
        return (encode_raw_or_rle(input, run), None);
    }

    let mut counts = [0u32; 256];
    for &byte in input {
        counts[usize::from(byte)] += 1;
    }
    let run = counts[usize::from(input[0])] as usize == input.len();
    if run {
        return (encode_raw_or_rle(input, true), None);
    }

    let raw_size = input.len() + raw_header_size(input.len());
    let single = input.len() < 1024;
    let streams = if single { 1usize } else { 4usize };
    let jump = if single { 0usize } else { 6usize };

    // Estimate reuse bounds directly from `counts` (256 iterations, zero stream encoding).
    let reuse_bounds = previous.and_then(|prev| {
        let bits = prev.bit_count(&counts)?;
        let body_lo = jump + (bits + streams).div_ceil(8);
        let body_hi = body_lo + (streams - 1);
        let lo = huf_header_width(input.len(), body_lo, single)? + body_lo;
        let hi = huf_header_width(input.len(), body_hi, single).unwrap_or(5) + body_hi;
        Some((lo, hi))
    });

    // Build length-limited widths on stack (zero heap allocation).
    let fresh_widths = tinyimg_entropy::byte_code_lengths(&counts, 11);
    let fresh_info = fresh_widths.and_then(|widths| {
        let mut fresh_bits = 0usize;
        let mut last = 0usize;
        let mut depth = 0u8;
        for (sym, (&c, &w)) in counts.iter().zip(&widths).enumerate() {
            if c != 0 {
                last = sym;
                fresh_bits += c as usize * usize::from(w);
                if w > depth {
                    depth = w;
                }
            }
        }
        let body_no_tree_lo = jump + (fresh_bits + streams).div_ceil(8);
        // Fast reject if even with minimal 2-byte tree header, fresh can't beat raw or guaranteed reuse.
        let min_hdr = huf_header_width(input.len(), body_no_tree_lo + 2, single)?;
        let min_fresh = min_hdr + 2 + body_no_tree_lo;
        if min_fresh >= raw_size {
            return None;
        }
        if let Some((_, reuse_hi)) = reuse_bounds {
            if min_fresh >= reuse_hi && reuse_hi < raw_size {
                return None;
            }
        }
        let mut weights = [0u8; 256];
        let mut distribution = [0u16; 12];
        for (weight, width) in weights.iter_mut().zip(widths) {
            if width != 0 {
                *weight = depth + 1 - width;
                distribution[usize::from(*weight)] += 1;
            }
        }
        let header = tree_header(&weights[..last])?;
        let body_lo = header.len() + body_no_tree_lo;
        let body_hi = body_lo + (streams - 1);
        let lo = huf_header_width(input.len(), body_lo, single)? + body_lo;
        let hi = huf_header_width(input.len(), body_hi, single).unwrap_or(5) + body_hi;
        if lo >= raw_size {
            return None;
        }
        Some((widths, weights, distribution, header, lo, hi))
    });

    // Decide whether reuse, fresh, or raw wins — packing ONLY the winner (or both on a <=3B tie).
    match (reuse_bounds, fresh_info) {
        (Some((r_lo, r_hi)), Some((widths, weights, dist, tree_hdr, f_lo, f_hi))) => {
            if r_hi <= f_lo && r_hi < raw_size {
                if let Some(packed) = previous.unwrap().pack(input, Vec::new(), 3) {
                    if packed.len() < raw_size {
                        return (packed, None);
                    }
                }
            } else if f_hi < r_lo {
                let tree = build_huffman(widths, &weights, dist);
                if let Some(packed) = tree.pack(input, tree_hdr, 2) {
                    if packed.len() < raw_size {
                        return (packed, Some(tree));
                    }
                }
            } else {
                // Close tie (within stream byte-alignment slack): pack cheaper candidate first.
                let mut best: Option<(Vec<u8>, Option<Huffman>)> = None;
                let mut limit = raw_size;
                if r_lo < limit {
                    if let Some(packed) = previous.unwrap().pack(input, Vec::new(), 3) {
                        if packed.len() < limit {
                            limit = packed.len();
                            best = Some((packed, None));
                        }
                    }
                }
                if f_lo < limit {
                    let tree = build_huffman(widths, &weights, dist);
                    if let Some(packed) = tree.pack(input, tree_hdr, 2) {
                        if packed.len() < limit {
                            best = Some((packed, Some(tree)));
                        }
                    }
                }
                if let Some(res) = best {
                    return res;
                }
            }
        }
        (Some((r_lo, _)), None) => {
            if r_lo < raw_size {
                if let Some(packed) = previous.unwrap().pack(input, Vec::new(), 3) {
                    if packed.len() < raw_size {
                        return (packed, None);
                    }
                }
            }
        }
        (None, Some((widths, weights, dist, tree_hdr, _, _))) => {
            let tree = build_huffman(widths, &weights, dist);
            if let Some(packed) = tree.pack(input, tree_hdr, 2) {
                if packed.len() < raw_size {
                    return (packed, Some(tree));
                }
            }
        }
        (None, None) => {}
    }

    (encode_raw_or_rle(input, false), None)
}

fn encode_raw_or_rle(input: &[u8], run: bool) -> Vec<u8> {
    let width = raw_header_size(input.len());
    let kind = u32::from(run);
    let len = input.len() as u32;
    let header = match width {
        1 => len << 3 | kind,
        2 => len << 4 | 4 | kind,
        _ => len << 4 | 12 | kind,
    };
    let mut output = Vec::with_capacity(width + if run { 1 } else { input.len() });
    output.extend_from_slice(&header.to_le_bytes()[..width]);
    output.extend_from_slice(if run { &input[..1] } else { input });
    output
}

#[inline(always)]
fn raw_header_size(size: usize) -> usize {
    if size < 32 {
        1
    } else if size < 4096 {
        2
    } else {
        3
    }
}

#[inline(always)]
fn huf_header_width(input_len: usize, body_len: usize, single: bool) -> Option<usize> {
    let size = input_len.max(body_len);
    match size {
        0..=1023 => Some(3),
        1024..=16_383 if !single => Some(4),
        16_384..=262_143 if !single => Some(5),
        _ => None,
    }
}

fn build_huffman(widths: [u8; 256], weights: &[u8; 256], distribution: [u16; 12]) -> Huffman {
    let mut next = [0u16; 12];
    for weight in 2..next.len() {
        next[weight] = next[weight - 1] + (distribution[weight - 1] << (weight - 2));
    }
    let codes: [u16; 256] = std::array::from_fn(|symbol| {
        let weight = usize::from(weights[symbol]);
        if weight == 0 {
            return 0;
        }
        let code = next[weight] >> (weight - 1);
        next[weight] += 1 << (weight - 1);
        code
    });
    Huffman { widths, codes }
}

pub(super) struct Huffman {
    widths: [u8; 256],
    codes: [u16; 256],
}

impl Huffman {
    #[inline]
    fn bit_count(&self, counts: &[u32; 256]) -> Option<usize> {
        let mut bits = 0usize;
        for (&count, &width) in counts.iter().zip(&self.widths) {
            if count != 0 {
                if width == 0 {
                    return None;
                }
                bits += count as usize * usize::from(width);
            }
        }
        Some(bits)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn reuse(&self, input: &[u8], baseline: usize) -> Option<Vec<u8>> {
        if input.len() < 32 || baseline <= 4 {
            return None;
        }
        let mut bits = 0usize;
        for &literal in input {
            let width = self.widths[usize::from(literal)];
            if width == 0 {
                return None;
            }
            bits += usize::from(width);
        }
        let streams = if input.len() < 1024 { 1 } else { 4 };
        let jump_table = if streams == 1 { 0 } else { 6 };
        let lower_bound = 3 + jump_table + (bits + streams).div_ceil(8);
        if lower_bound >= baseline {
            return None;
        }
        self.pack(input, Vec::new(), 3)
            .filter(|packed| packed.len() < baseline)
    }

    #[inline]
    fn encode_stream(&self, literals: &[u8], out: &mut Vec<u8>) {
        let mut pending = 0u64;
        let mut bits = 0u8;
        let codes = &self.codes;
        let widths = &self.widths;
        for &byte in literals.iter().rev() {
            let symbol = usize::from(byte);
            pending |= u64::from(codes[symbol]) << bits;
            bits += widths[symbol];
            if bits >= 32 {
                out.extend_from_slice(&(pending as u32).to_le_bytes());
                pending >>= 32;
                bits -= 32;
            }
        }
        pending |= 1u64 << bits;
        bits += 1;
        while bits >= 8 {
            out.push(pending as u8);
            pending >>= 8;
            bits -= 8;
        }
        if bits != 0 {
            out.push(pending as u8);
        }
    }

    fn pack(&self, input: &[u8], mut body: Vec<u8>, kind: u64) -> Option<Vec<u8>> {
        let single = input.len() < 1024;
        body.reserve(input.len() + 16);
        if single {
            self.encode_stream(input, &mut body);
        } else {
            let jump_pos = body.len();
            body.extend_from_slice(&[0u8; 6]);
            let chunk_size = input.len().div_ceil(4);
            let mut lens = [0u16; 3];
            let mut idx = 0;
            for chunk in input.chunks(chunk_size) {
                let before = body.len();
                self.encode_stream(chunk, &mut body);
                if idx < 3 {
                    lens[idx] = (body.len() - before) as u16;
                }
                idx += 1;
            }
            for (i, &len) in lens.iter().enumerate() {
                body[jump_pos + i * 2..jump_pos + i * 2 + 2].copy_from_slice(&len.to_le_bytes());
            }
        }

        let size = input.len().max(body.len());
        let (format, width, bits) = match size {
            0..=1023 => (u64::from(!single), 3, 10),
            1024..=16_383 if !single => (2, 4, 14),
            16_384..=262_143 if !single => (3, 5, 18),
            _ => return None,
        };
        let header = ((body.len() as u64) << (4 + bits))
            | ((input.len() as u64) << 4)
            | (format << 2)
            | kind;
        let mut output = Vec::with_capacity(width + body.len());
        output.extend_from_slice(&header.to_le_bytes()[..width]);
        output.extend_from_slice(&body);
        Some(output)
    }
}

fn tree_header(weights: &[u8]) -> Option<Vec<u8>> {
    if let Some(coded) = fse::encode_weights(weights) {
        if weights.len() > 128 || coded.len() < weights.len().div_ceil(2) {
            let mut output = Vec::with_capacity(1 + coded.len());
            output.push(coded.len() as u8);
            output.extend_from_slice(&coded);
            return Some(output);
        }
    }
    if weights.len() > 128 {
        return None;
    }
    let mut output = Vec::with_capacity(1 + weights.len().div_ceil(2));
    output.push(127 + weights.len() as u8);
    for pair in weights.chunks(2) {
        output.push(pair[0] << 4 | pair.get(1).copied().unwrap_or(0));
    }
    Some(output)
}
