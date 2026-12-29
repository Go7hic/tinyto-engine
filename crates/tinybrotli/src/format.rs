//! Brotli stream fields from RFC 7932 sections 4 through 9.

use super::{
    bits::{Reader, Writer},
    invalid,
};
use std::io;

pub(super) const MAX_META_BLOCK: usize = 1 << 24;
pub(super) const LAST_DISTANCES: [usize; 4] = [4, 11, 15, 16];

pub(super) fn read_window(bits: &mut Reader<'_>) -> io::Result<u8> {
    if bits.take(1)? == 0 {
        return Ok(16);
    }
    let wide = bits.take(3)? as u8;
    if wide != 0 {
        return Ok(17 + wide);
    }
    match bits.take(3)? as u8 {
        0 => Ok(17),
        1 => Err(invalid("unsupported Brotli window header")),
        narrow => Ok(8 + narrow),
    }
}

pub(super) fn write_window(bits: &mut Writer, width: u8) {
    match width {
        10..=15 => bits.put((u32::from(width - 8) << 4) | 1, 7),
        16 => bits.put(0, 1),
        17 => bits.put(1, 7),
        18..=24 => bits.put((u32::from(width - 17) << 1) | 1, 4),
        _ => unreachable!("Brotli window width"),
    }
}

pub(super) fn meta_length(bits: &mut Reader<'_>) -> io::Result<usize> {
    let nibbles = bits.take(2)? as u8 + 4;
    if nibbles == 7 {
        return Err(invalid("Brotli stream contains embedded metadata"));
    }
    let length = bits.take(nibbles * 4)? as usize;
    if nibbles > 4 && length >> ((nibbles - 1) * 4) == 0 {
        return Err(invalid("non-minimal Brotli meta-block length"));
    }
    Ok(length + 1)
}

pub(super) fn write_meta(bits: &mut Writer, length: usize, last: bool, raw: bool) {
    debug_assert!(length <= MAX_META_BLOCK && (!raw || !last) && (length != 0 || last));
    bits.put(u32::from(last), 1);
    if last {
        bits.put(u32::from(length == 0), 1);
    }
    if length == 0 {
        return;
    }
    let value = (length - 1) as u32;
    let nibbles = (32 - value.leading_zeros()).div_ceil(4).max(4);
    bits.put(nibbles - 4, 2);
    bits.put(value, (nibbles * 4) as u8);
    if !last {
        bits.put(u32::from(raw), 1);
    }
}

pub(super) fn read_count(bits: &mut Reader<'_>) -> io::Result<usize> {
    if bits.take(1)? == 0 {
        return Ok(1);
    }
    let width = bits.take(3)? as u8;
    Ok(1 + (1 << width) + bits.take(width)? as usize)
}

pub(super) fn write_count(bits: &mut Writer, count: usize) {
    if count == 1 {
        bits.put(0, 1);
    } else {
        let width = (count - 1).ilog2() as u8;
        bits.put(1 | (u32::from(width) << 1), 4);
        bits.put((count - 1 - (1 << width)) as u32, width);
    }
}

pub(super) const INSERT_BITS: [u8; 24] = [
    0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 12, 14, 24,
];
pub(super) const COPY_BITS: [u8; 24] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 24,
];
pub(super) const BLOCK_BITS: [u8; 26] = [
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 24,
];

pub(super) const INSERT_BASE: [usize; 24] = bases(0, &INSERT_BITS);
pub(super) const COPY_BASE: [usize; 24] = bases(2, &COPY_BITS);
pub(super) const BLOCK_BASE: [usize; 26] = bases(1, &BLOCK_BITS);

const fn bases<const N: usize>(start: usize, bits: &[u8; N]) -> [usize; N] {
    let mut values = [start; N];
    let mut i = 1;
    while i < N {
        values[i] = values[i - 1] + (1 << bits[i - 1]);
        i += 1;
    }
    values
}

// Each group contains eight insert-length codes and eight copy-length codes.
const LENGTH_CLASSES: [(usize, usize); 11] = [
    (0, 0),
    (0, 8),
    (0, 0),
    (0, 8),
    (8, 0),
    (8, 8),
    (0, 16),
    (16, 0),
    (8, 16),
    (16, 8),
    (16, 16),
];

#[inline(always)]
pub(super) fn lengths(bits: &mut Reader<'_>, symbol: usize) -> io::Result<(usize, usize)> {
    let (insert, copy) = LENGTH_CLASSES[symbol >> 6];
    let insert = insert + ((symbol >> 3) & 7);
    let copy = copy + (symbol & 7);
    let ib = INSERT_BITS[insert];
    let ins_extra = if ib == 0 {
        0
    } else {
        bits.take(ib)? as usize
    };
    let cb = COPY_BITS[copy];
    let cpy_extra = if cb == 0 {
        0
    } else {
        bits.take(cb)? as usize
    };
    Ok((INSERT_BASE[insert] + ins_extra, COPY_BASE[copy] + cpy_extra))
}

#[inline(always)]
pub(super) fn command_symbol(insert: usize, copy: usize, repeat: bool) -> usize {
    const EXPLICIT: [[usize; 3]; 3] = [[2, 3, 6], [4, 5, 8], [7, 9, 10]];
    let group = if repeat && insert < 8 && copy < 16 {
        copy >> 3
    } else {
        EXPLICIT[insert >> 3][copy >> 3]
    };
    (group << 6) | ((insert & 7) << 3) | (copy & 7)
}

const BIASES: [isize; 6] = [-1, 1, -2, 2, -3, 3];

#[inline(always)]
pub(super) fn short_distance(recent: &[usize; 4], code: usize) -> Option<usize> {
    let distance = match code {
        0..=3 => recent[code],
        4..=9 => recent[0].checked_add_signed(BIASES[code - 4])?,
        10..=15 => recent[1].checked_add_signed(BIASES[code - 10])?,
        _ => return None,
    };
    (distance != 0).then_some(distance)
}

#[inline(always)]
pub(super) fn push_distance(recent: &mut [usize; 4], distance: usize) {
    *recent = [distance, recent[0], recent[1], recent[2]];
}

#[inline(always)]
pub(super) fn distance(
    bits: &mut Reader<'_>,
    code: usize,
    recent: &[usize; 4],
    postfix: u8,
    direct: usize,
) -> io::Result<usize> {
    if code < 16 {
        return short_distance(recent, code)
            .ok_or_else(|| invalid("invalid Brotli repeat distance"));
    }
    let code = code - 16;
    if code < direct {
        return Ok(code + 1);
    }
    let code = code - direct;
    let prefix = code >> postfix;
    let last = code & ((1 << postfix) - 1);
    let width = 1 + (prefix >> 1);
    let first = ((2 + (prefix & 1)) << width) - 4;
    let extra = bits.take(width as u8)? as usize;
    Ok(((first + extra) << postfix) + last + direct + 1)
}

// RFC 7932 §7.2 uses one context each for lengths 2, 3 and 4,
// and one context for longer copies.
#[inline]
pub(super) fn distance_context(length: usize) -> usize {
    (length - 2).min(3)
}
