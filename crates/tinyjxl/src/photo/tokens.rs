//! Block-packed, reverse-readable scan tokens, independent of the output codestream.
use super::{CONTEXT_SHIFT, COPY_FLAG};

const BLOCK: usize = 128;

#[derive(Clone, Copy)]
struct Layout {
    count: usize,
    base: u32,
    context_bits: u32,
    value_bits: u32,
    copies: bool,
}

impl Layout {
    fn new(tokens: &[u32]) -> Option<Self> {
        let mut lo = u32::MAX;
        let (mut hi, mut value, mut copies) = (0, 0, false);
        for &token in tokens {
            let context = (token & !COPY_FLAG) >> CONTEXT_SHIFT;
            lo = lo.min(context);
            hi = hi.max(context);
            value |= token & 0xffff;
            copies |= token & COPY_FLAG != 0;
        }
        (hi < 512).then(|| Self {
            count: tokens.len(),
            base: lo,
            context_bits: u32::BITS - (hi - lo).leading_zeros(),
            value_bits: u32::BITS - value.leading_zeros(),
            copies,
        })
    }

    fn width(self) -> u32 {
        self.context_bits + self.value_bits + u32::from(self.copies)
    }

    fn bytes(self) -> usize {
        (self.count * self.width() as usize).div_ceil(8)
    }

    fn header(self) -> u32 {
        (self.count - 1) as u32
            | (self.base << 7)
            | (self.context_bits << 16)
            | (self.value_bits << 20)
            | (u32::from(self.copies) << 25)
    }

    fn from_header(header: u32) -> Self {
        Self {
            count: (header as usize & 127) + 1,
            base: (header >> 7) & 511,
            context_bits: (header >> 16) & 15,
            value_bits: (header >> 20) & 31,
            copies: header & (1 << 25) != 0,
        }
    }
}

pub(super) struct PackedTokens(Box<[u8]>);

impl PackedTokens {
    pub(super) fn new(tokens: &[u32], limit: usize) -> Option<Self> {
        let mut bytes = 0;
        for block in tokens.chunks(BLOCK) {
            bytes += Layout::new(block)?.bytes() + 4;
            if bytes > limit {
                return None;
            }
        }
        let mut output = Vec::with_capacity(bytes);
        for block in tokens.chunks(BLOCK) {
            let layout = Layout::new(block).unwrap();
            let (mut buffer, mut bits) = (0u64, 0);
            for &token in block {
                let context = ((token & !COPY_FLAG) >> CONTEXT_SHIFT) - layout.base;
                let code = (token & 0xffff)
                    | (context << layout.value_bits)
                    | (u32::from(token & COPY_FLAG != 0)
                        << (layout.value_bits + layout.context_bits));
                buffer |= u64::from(code) << bits;
                bits += layout.width();
                while bits >= 8 {
                    output.push(buffer as u8);
                    buffer >>= 8;
                    bits -= 8;
                }
            }
            if bits != 0 {
                output.push(buffer as u8);
            }
            output.extend_from_slice(&layout.header().to_le_bytes());
        }
        debug_assert_eq!(output.len(), bytes);
        Some(Self(output.into_boxed_slice()))
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn reversed(&self) -> impl Iterator<Item = u32> + '_ {
        let mut remaining = self.0.as_ref();
        let mut payload = &[][..];
        let mut layout = Layout::from_header(0);
        let mut count = 0;
        std::iter::from_fn(move || {
            if count == 0 {
                if remaining.is_empty() {
                    return None;
                }
                let end = remaining.len() - 4;
                layout =
                    Layout::from_header(u32::from_le_bytes(remaining[end..].try_into().unwrap()));
                let start = end - layout.bytes();
                payload = &remaining[start..end];
                remaining = &remaining[..start];
                count = layout.count;
            }
            count -= 1;
            let bit = count * layout.width() as usize;
            let start = bit / 8;
            let mut bytes = [0; 8];
            let len = (payload.len() - start).min(8);
            bytes[..len].copy_from_slice(&payload[start..start + len]);
            let code =
                (u64::from_le_bytes(bytes) >> (bit % 8)) as u32 & ((1 << layout.width()) - 1);
            let value = code & ((1 << layout.value_bits) - 1);
            let context =
                ((code >> layout.value_bits) & ((1 << layout.context_bits) - 1)) + layout.base;
            let copy = (code >> (layout.value_bits + layout.context_bits)) != 0;
            Some(value | (context << CONTEXT_SHIFT) | if copy { COPY_FLAG } else { 0 })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_tokens_preserve_fields_and_budget() {
        for count in [0, 1, 127, 128, 129, 257, 2049] {
            for pattern in 0..4 {
                let expected: Vec<_> = (0..count)
                    .map(|i| match pattern {
                        0 => 511 << CONTEXT_SHIFT,
                        1 => i as u32 % 2048 | ((i as u32 % 512) << CONTEXT_SHIFT),
                        2 => COPY_FLAG | 65535 | ((i as u32 % 512) << CONTEXT_SHIFT),
                        _ => {
                            let copy = if i % 5 == 0 { COPY_FLAG } else { 0 };
                            copy | ((i * 7919) as u16 as u32)
                                | (((i * 37) as u32 % 512) << CONTEXT_SHIFT)
                        }
                    })
                    .collect();
                let packed = PackedTokens::new(&expected, usize::MAX).unwrap();
                assert_eq!(
                    packed.reversed().collect::<Vec<_>>(),
                    expected.iter().rev().copied().collect::<Vec<_>>()
                );
                assert!(PackedTokens::new(&expected, packed.len()).is_some());
                if packed.len() != 0 {
                    assert!(PackedTokens::new(&expected, packed.len() - 1).is_none());
                }
            }
        }
        assert!(PackedTokens::new(&[512 << CONTEXT_SHIFT], usize::MAX).is_none());
    }
}
