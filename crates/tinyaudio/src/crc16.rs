//! Carry-less multiplication for the audio CRC-16 polynomial 0x8005.

const fn power_mod(mut exponent: usize) -> u64 {
    let mut value = 1u16;
    while exponent != 0 {
        let high = value & 0x8000;
        value <<= 1;
        if high != 0 {
            value ^= 0x8005;
        }
        exponent -= 1;
    }
    value as u64
}

#[inline]
fn block<const REFLECTED: bool>(bytes: &[u8; 16]) -> u128 {
    if REFLECTED {
        u128::from_le_bytes(*bytes).reverse_bits()
    } else {
        u128::from_be_bytes(*bytes)
    }
}

#[target_feature(enable = "aes,neon")]
#[inline]
fn fold<const BITS: usize>(acc: u128, next: u128) -> u128 {
    use std::arch::aarch64::vmull_p64;
    let low = vmull_p64(acc as u64, const { power_mod(BITS) });
    let high = vmull_p64((acc >> 64) as u64, const { power_mod(BITS + 64) });
    next ^ low ^ high
}

/// Replaces a block-aligned prefix with sixteen bytes of the same remainder.
///
/// The caller must verify the AES and NEON CPU features.
#[target_feature(enable = "aes,neon")]
pub fn fold_prefix<const REFLECTED: bool>(blocks: &[[u8; 16]]) -> [u8; 16] {
    let (groups, blocks) = blocks.as_chunks::<4>();
    // Each lane advances by 512 bits. Rejoin the lanes 128 bits apart.
    let mut lanes = [0; 4];
    for group in groups {
        for (acc, bytes) in lanes.iter_mut().zip(group) {
            *acc = fold::<512>(*acc, block::<REFLECTED>(bytes));
        }
    }
    let mut acc = 0;
    for lane in lanes {
        acc = fold::<128>(acc, lane);
    }
    for bytes in blocks {
        acc = fold::<128>(acc, block::<REFLECTED>(bytes));
    }
    if REFLECTED {
        acc.reverse_bits().to_le_bytes()
    } else {
        acc.to_be_bytes()
    }
}
