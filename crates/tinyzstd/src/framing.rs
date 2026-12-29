//! Native parsing of ordinary Zstandard frames and block decoding.

use super::{invalid, native::decoder::BlockDecoder, FrameHeader, FRAME_MAGIC, MAX_FRAME_BYTES};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub(super) const MAX_BLOCK_SIZE: usize = 128 << 10;

/// Shared atomic decoded-byte budget enforced per Zstandard block across parallel frame workers.
pub(super) struct SharedBudget {
    remaining: AtomicUsize,
    reservation_failed: AtomicBool,
}

impl SharedBudget {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) fn new(limit: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(limit),
            reservation_failed: AtomicBool::new(false),
        }
    }

    pub(super) fn reservation_failed(&self) -> bool {
        self.reservation_failed.load(Ordering::Relaxed)
    }

    /// Reserve an upper bound. If it cannot fit, the caller must verify the budget serially.
    pub(super) fn try_reserve(&self, need: usize) -> bool {
        if self.reservation_failed() {
            return false;
        }
        if need == 0 {
            return true;
        }
        let mut cur = self.remaining.load(Ordering::Relaxed);
        loop {
            if cur < need {
                self.reservation_failed.store(true, Ordering::Relaxed);
                return false;
            }
            match self.remaining.compare_exchange_weak(
                cur,
                cur - need,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(next) => cur = next,
            }
        }
    }

    pub(super) fn release(&self, unused: usize) {
        if unused != 0 && !self.reservation_failed() {
            self.remaining.fetch_add(unused, Ordering::Relaxed);
        }
    }
}

impl FrameHeader {
    pub(super) fn read(frame: &[u8]) -> io::Result<Self> {
        let bytes = frame
            .strip_prefix(&FRAME_MAGIC)
            .ok_or_else(|| invalid("skippable or unrecognized frame"))?;
        let (&flags, bytes) = bytes
            .split_first()
            .ok_or_else(|| invalid("truncated frame header"))?;
        if flags & 0x08 != 0 {
            return Err(invalid("reserved frame header bit is set"));
        }
        if flags & 0x03 != 0 {
            return Err(invalid("frame carries a dictionary ID"));
        }
        let single = flags & 0x20 != 0;
        let (window, fields) = if single {
            (None, bytes)
        } else {
            let (&descriptor, fields) = bytes
                .split_first()
                .ok_or_else(|| invalid("truncated window descriptor"))?;
            let base = 1u64 << (10 + (descriptor >> 3));
            (Some(base + (base / 8) * u64::from(descriptor & 7)), fields)
        };
        let size_width = [usize::from(single), 2, 4, 8][usize::from(flags >> 6)];
        let (field, body) = fields
            .split_at_checked(size_width)
            .ok_or_else(|| invalid("truncated frame content size"))?;
        let size = if field.is_empty() {
            None
        } else {
            let mut number = [0; 8];
            number[..size_width].copy_from_slice(field);
            Some(u64::from_le_bytes(number) + if size_width == 2 { 256 } else { 0 })
        };
        let window = window
            .or(size)
            .ok_or_else(|| invalid("frame has no window"))?;
        if window > MAX_FRAME_BYTES as u64 {
            return Err(invalid("frame window exceeds 64 MiB"));
        }
        Ok(Self {
            size,
            window,
            checksum: flags & 4 != 0,
            header_len: frame.len() - body.len(),
        })
    }

    fn checksum_bytes(self) -> usize {
        if self.checksum {
            4
        } else {
            0
        }
    }

    fn block_limit(self) -> usize {
        (self.window as usize).min(MAX_BLOCK_SIZE)
    }
}

#[derive(PartialEq, Eq)]
enum BlockKind {
    Raw,
    Rle,
    Compressed,
}

struct Block<'a> {
    kind: BlockKind,
    size: usize,
    last: bool,
    payload: &'a [u8],
}

fn block<'a>(remaining: &mut &'a [u8], max_size: usize) -> io::Result<Block<'a>> {
    let (header, body) = remaining
        .split_first_chunk::<3>()
        .ok_or_else(|| invalid("truncated block header"))?;
    let bits = u32::from_le_bytes([header[0], header[1], header[2], 0]);
    let kind = match (bits >> 1) & 3 {
        0 => BlockKind::Raw,
        1 => BlockKind::Rle,
        2 => BlockKind::Compressed,
        _ => return Err(invalid("reserved block type")),
    };
    let size = (bits >> 3) as usize;
    if size > max_size {
        return Err(invalid("block exceeds its frame window"));
    }
    let encoded = if kind == BlockKind::Rle { 1 } else { size };
    let (payload, rest) = body
        .split_at_checked(encoded)
        .ok_or_else(|| invalid("truncated block payload"))?;
    *remaining = rest;
    Ok(Block {
        kind,
        size,
        last: bits & 1 != 0,
        payload,
    })
}

pub(super) fn frame_len(source: &[u8], header: FrameHeader) -> io::Result<usize> {
    let mut rest = source
        .get(header.header_len..)
        .ok_or_else(|| invalid("truncated frame header"))?;
    while !block(&mut rest, header.block_limit())?.last {}
    let checksum = header.checksum_bytes();
    if checksum > rest.len() {
        return Err(invalid("truncated frame checksum"));
    }
    Ok(source.len() - rest.len() + checksum)
}

pub(super) enum Output<'a> {
    Decode(Vec<u8>),
    Verify { bytes: &'a [u8], position: usize },
}

impl Output<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Decode(bytes) => bytes.len(),
            Self::Verify { position, .. } => *position,
        }
    }

    fn reserve_block(&mut self, count: usize, limit: usize) -> io::Result<()> {
        if let Self::Decode(bytes) = self {
            let needed = bytes.len() + count;
            if needed > bytes.capacity() {
                let capacity = needed.max(bytes.capacity().saturating_mul(2)).min(limit);
                bytes
                    .try_reserve_exact(capacity - bytes.len())
                    .map_err(io::Error::other)?;
            }
        }
        Ok(())
    }

    pub(super) fn write(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            Self::Decode(bytes) => bytes.extend_from_slice(data),
            Self::Verify { bytes, position } => {
                let end = *position + data.len();
                if bytes.get(*position..end) != Some(data) {
                    return Err(invalid("decoded literal bytes differ"));
                }
                *position = end;
            }
        }
        Ok(())
    }

    fn repeat(&mut self, byte: u8, count: usize) -> io::Result<()> {
        match self {
            Self::Decode(bytes) => bytes.resize(bytes.len() + count, byte),
            Self::Verify { bytes, position } => {
                let end = *position + count;
                if !bytes
                    .get(*position..end)
                    .is_some_and(|span| span.iter().all(|&v| v == byte))
                {
                    return Err(invalid("decoded repeated bytes differ"));
                }
                *position = end;
            }
        }
        Ok(())
    }

    pub(super) fn copy_match(&mut self, distance: usize, count: usize) -> io::Result<()> {
        match self {
            Self::Decode(bytes) => {
                let start = bytes.len() - distance;
                if distance == 1 {
                    bytes.resize(bytes.len() + count, bytes[start]);
                } else {
                    // Matches can overlap the output being written. Copy the
                    // verified prefix in progressively larger chunks.
                    let mut available = distance;
                    let mut remaining = count;
                    while remaining != 0 {
                        let length = remaining.min(available);
                        bytes.extend_from_within(start..start + length);
                        remaining -= length;
                        available += length;
                    }
                }
            }
            Self::Verify { bytes, position } => {
                let start = *position - distance;
                let end = *position + count;
                // Earlier bytes have already been checked, so equal slices
                // also establish the correctness of an overlapping match.
                let target = bytes
                    .get(*position..end)
                    .ok_or_else(|| invalid("decoded match exceeds the expected size"))?;
                if bytes[start..start + count] != *target {
                    return Err(invalid("decoded match bytes differ"));
                }
                *position = end;
            }
        }
        Ok(())
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Self::Decode(bytes) => bytes,
            Self::Verify { bytes, position } => &bytes[..*position],
        }
    }
}

pub(super) fn decode_frame(frame: &[u8], header: FrameHeader, limit: usize) -> io::Result<Vec<u8>> {
    decode_frame_with_budget(frame, header, limit, None)
}

pub(super) fn decode_frame_with_budget(
    frame: &[u8],
    header: FrameHeader,
    limit: usize,
    budget: Option<&SharedBudget>,
) -> io::Result<Vec<u8>> {
    let initial = header.size.map_or(0, |s| (s as usize).min(limit).min(1 << 20));
    let mut output = Output::Decode(Vec::with_capacity(initial));
    decode(frame, header, limit, &mut output, true, budget)?;
    let Output::Decode(bytes) = output else {
        unreachable!()
    };
    Ok(bytes)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn verify_frame(frame: &[u8], header: FrameHeader, expected: &[u8]) -> io::Result<()> {
    let mut output = Output::Verify {
        bytes: expected,
        position: 0,
    };
    decode(frame, header, expected.len(), &mut output, true, None)?;
    if output.len() != expected.len() {
        return Err(invalid(
            "decoded frame is shorter than the expected payload",
        ));
    }
    Ok(())
}

pub(super) fn verify_frame_unchecked_checksum(
    frame: &[u8],
    header: FrameHeader,
    expected: &[u8],
) -> io::Result<()> {
    let mut output = Output::Verify {
        bytes: expected,
        position: 0,
    };
    decode(frame, header, expected.len(), &mut output, false, None)?;
    if output.len() != expected.len() {
        return Err(invalid(
            "decoded frame is shorter than the expected payload",
        ));
    }
    Ok(())
}

fn decode(
    frame: &[u8],
    header: FrameHeader,
    limit: usize,
    output: &mut Output<'_>,
    verify_checksum: bool,
    budget: Option<&SharedBudget>,
) -> io::Result<()> {
    let checksum_at = frame
        .len()
        .checked_sub(header.checksum_bytes())
        .ok_or_else(|| invalid("truncated frame checksum"))?;
    let mut rest = frame
        .get(header.header_len..checksum_at)
        .ok_or_else(|| invalid("truncated frame body"))?;
    let block_limit = header.block_limit();
    let mut decoder = None;
    loop {
        let next = block(&mut rest, block_limit)?;
        let remaining = limit - output.len();
        let reserved = match next.kind {
            BlockKind::Compressed => block_limit.min(remaining),
            _ if next.size <= remaining => next.size,
            _ => return Err(invalid("decoded size exceeds the recompression limit")),
        };
        if budget.is_some_and(|b| !b.try_reserve(reserved)) {
            return Err(invalid("parallel decode reservation unavailable"));
        }
        output.reserve_block(reserved, limit)?;
        match next.kind {
            BlockKind::Raw => output.write(next.payload)?,
            BlockKind::Rle => output.repeat(next.payload[0], next.size)?,
            BlockKind::Compressed => {
                let before = output.len();
                let decoded = decoder.get_or_insert_with(BlockDecoder::default).decode(
                    next.payload,
                    output,
                    reserved,
                    header.window as usize,
                );
                if let Some(b) = budget {
                    let produced = output.len() - before;
                    b.release(reserved - produced);
                }
                decoded?;
            }
        }
        if next.last {
            break;
        }
    }
    if !rest.is_empty() || header.size.is_some_and(|size| size != output.len() as u64) {
        return Err(invalid("decoded frame length differs from its header"));
    }
    if verify_checksum
        && header.checksum
        && xxh64_checksum(output.bytes()).to_le_bytes() != frame[checksum_at..]
    {
        return Err(invalid("frame content checksum differs"));
    }
    Ok(())
}

// Zstandard stores the low 32 bits of seed-zero XXH64.
fn xxh64_checksum(bytes: &[u8]) -> u32 {
    const PRIME_1: u64 = 0x9e37_79b1_85eb_ca87;
    const PRIME_2: u64 = 0xc2b2_ae3d_27d4_eb4f;
    const PRIME_3: u64 = 0x1656_67b1_9e37_79f9;
    const PRIME_4: u64 = 0x85eb_ca77_c2b2_ae63;
    const PRIME_5: u64 = 0x27d4_eb2f_1656_67c5;

    fn mix_lane(accumulator: u64, word: u64) -> u64 {
        accumulator
            .wrapping_add(word.wrapping_mul(PRIME_2))
            .rotate_left(31)
            .wrapping_mul(PRIME_1)
    }

    let mut stripes = bytes.chunks_exact(32);
    let mut value = PRIME_5;
    if bytes.len() >= 32 {
        let mut lanes = [
            PRIME_1.wrapping_add(PRIME_2),
            PRIME_2,
            0,
            PRIME_1.wrapping_neg(),
        ];
        for stripe in &mut stripes {
            for (lane, word) in lanes.iter_mut().zip(stripe.chunks_exact(8)) {
                *lane = mix_lane(*lane, u64::from_le_bytes(word.try_into().unwrap()));
            }
        }
        value = lanes
            .into_iter()
            .zip([1, 7, 12, 18])
            .fold(0u64, |sum, (lane, shift)| {
                sum.wrapping_add(lane.rotate_left(shift))
            });
        for lane in lanes {
            value = (value ^ mix_lane(0, lane))
                .wrapping_mul(PRIME_1)
                .wrapping_add(PRIME_4);
        }
    }
    value = value.wrapping_add(bytes.len() as u64);
    let mut tail = stripes.remainder().chunks_exact(8);
    for word in &mut tail {
        value ^= mix_lane(0, u64::from_le_bytes(word.try_into().unwrap()));
        value = value
            .rotate_left(27)
            .wrapping_mul(PRIME_1)
            .wrapping_add(PRIME_4);
    }
    let mut bytes = tail.remainder();
    if let Some((word, rest)) = bytes.split_first_chunk::<4>() {
        value ^= u64::from(u32::from_le_bytes(*word)).wrapping_mul(PRIME_1);
        value = value
            .rotate_left(23)
            .wrapping_mul(PRIME_2)
            .wrapping_add(PRIME_3);
        bytes = rest;
    }
    for &byte in bytes {
        value ^= u64::from(byte).wrapping_mul(PRIME_5);
        value = value.rotate_left(11).wrapping_mul(PRIME_1);
    }
    value = (value ^ (value >> 33)).wrapping_mul(PRIME_2);
    value = (value ^ (value >> 29)).wrapping_mul(PRIME_3);
    (value ^ (value >> 32)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use zstd::zstd_safe::CParameter;

    fn checksum(payload: &[u8]) -> [u8; 4] {
        let mut encoder = zstd::bulk::Compressor::new(1).unwrap();
        encoder
            .set_parameter(CParameter::ChecksumFlag(true))
            .unwrap();
        let frame = encoder.compress(payload).unwrap();
        frame[frame.len() - 4..].try_into().unwrap()
    }

    fn append_block(frame: &mut Vec<u8>, size: usize, kind: u32, last: bool, payload: &[u8]) {
        let value = ((size as u32) << 3) | (kind << 1) | u32::from(last);
        frame.extend_from_slice(&value.to_le_bytes()[..3]);
        frame.extend_from_slice(payload);
    }

    #[test]
    fn checksum_matches_the_reference_across_lane_and_stripe_boundaries() {
        let data: Vec<u8> = (0..8192)
            .map(|i: usize| (i.wrapping_mul(193) ^ (i >> 3)) as u8)
            .collect();
        for len in (0..70).chain([127, 128, 129, 1023, 4096, 8192]) {
            assert_eq!(
                xxh64_checksum(&data[..len]).to_le_bytes(),
                checksum(&data[..len])
            );
        }
    }

    #[test]
    fn raw_and_repeat_blocks_decode_with_unknown_size_and_checksum() {
        let raw_payload = b"Mixed raw data in a frame";
        let mut decoded = raw_payload.to_vec();
        decoded.extend(std::iter::repeat_n(29, 767));
        decoded.extend_from_slice(b"tail");
        let mut frame = [FRAME_MAGIC.as_slice(), &[4, 0]].concat();
        append_block(&mut frame, raw_payload.len(), 0, false, raw_payload);
        append_block(&mut frame, 767, 1, false, &[29]);
        append_block(&mut frame, 4, 0, true, b"tail");
        frame.extend(checksum(&decoded));
        let header = FrameHeader::read(&frame).unwrap();
        assert_eq!(header.size, None);
        assert_eq!(frame_len(&frame, header).unwrap(), frame.len());
        assert_eq!(
            zstd::bulk::decompress(&frame, decoded.len()).unwrap(),
            decoded
        );
        assert_eq!(
            decode_frame(&frame, header, decoded.len()).unwrap(),
            decoded
        );
        assert!(decode_frame(&frame, header, decoded.len() - 1).is_err());
        for end in header.header_len..frame.len() {
            assert!(frame_len(&frame[..end], header).is_err(), "length {end}");
        }
        *frame.last_mut().unwrap() ^= 1;
        assert!(decode_frame(&frame, header, decoded.len()).is_err());
    }

    #[test]
    fn content_sizes_and_frame_spans_match_the_reference() {
        for (flag, field, size) in [
            (0x20, vec![0], 0),
            (0x60, vec![17, 0], 273),
            (0xa0, 65792u32.to_le_bytes().to_vec(), 65792),
            (0xe0, 4096u64.to_le_bytes().to_vec(), 4096),
        ] {
            let mut frame = [FRAME_MAGIC.as_slice(), &[flag], &field].concat();
            append_block(
                &mut frame,
                size,
                if size == 0 { 0 } else { 1 },
                true,
                if size == 0 { &[] } else { &[13] },
            );
            let span = frame.len();
            frame.extend_from_slice(&FRAME_MAGIC);
            let header = FrameHeader::read(&frame).unwrap();
            assert_eq!(header.size, Some(size as u64));
            assert_eq!(header.window, size as u64);
            assert_eq!(frame_len(&frame, header).unwrap(), span);
            assert_eq!(
                zstd::zstd_safe::find_frame_compressed_size(&frame).unwrap(),
                span
            );
            assert_eq!(
                decode_frame(&frame[..span], header, size).unwrap(),
                vec![13; size]
            );
        }
    }

    #[test]
    fn decodes_compressed_blocks_and_checks_the_expected_bytes() {
        let source = b"records, values and fields\n".repeat(700);
        let frame = zstd::bulk::compress(&source, 3).unwrap();
        let header = FrameHeader::read(&frame).unwrap();
        assert_eq!(frame_len(&frame, header).unwrap(), frame.len());
        assert_eq!(decode_frame(&frame, header, source.len()).unwrap(), source);
        verify_frame(&frame, header, &source).unwrap();
    }
    #[test]
    fn matches_external_compressed_frames_with_and_without_size() {
        let mut random = 0x23a4_dc65u32;
        let payload: Vec<_> = (0..(3 * MAX_BLOCK_SIZE + 999))
            .map(|index| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                match index % 991 {
                    0..=315 => b"ledger row value and timestamp\n"[index % 31],
                    316..=620 => (random % 11) as u8,
                    621..=841 => (index % 183) as u8,
                    _ => random as u8,
                }
            })
            .collect();
        for (level, size, checksum) in [
            (-6, true, false),
            (1, false, true),
            (3, true, true),
            (8, false, false),
            (15, true, true),
        ] {
            let mut encoder = zstd::bulk::Compressor::new(level).unwrap();
            encoder
                .set_parameter(CParameter::ContentSizeFlag(size))
                .unwrap();
            encoder
                .set_parameter(CParameter::ChecksumFlag(checksum))
                .unwrap();
            let frame = encoder.compress(&payload).unwrap();
            let header = FrameHeader::read(&frame).unwrap();
            assert_eq!(header.size, size.then_some(payload.len() as u64));
            assert_eq!(header.checksum, checksum);
            assert_eq!(
                decode_frame(&frame, header, payload.len()).unwrap(),
                payload
            );
            verify_frame(&frame, header, &payload).unwrap();
            assert!(decode_frame(&frame, header, payload.len() - 1).is_err());
            let mut changed = payload.clone();
            changed[MAX_BLOCK_SIZE + 7] ^= 1;
            assert!(verify_frame(&frame, header, &changed).is_err());
        }
    }

    #[test]
    fn reuses_literal_and_sequence_tables_across_unrelated_blocks() {
        let mut frame = [FRAME_MAGIC.as_slice(), &[0, 0]].concat();
        let mut body = (2u32 | (4 << 4) | (3 << 14)).to_le_bytes()[..3].to_vec();
        body.extend([128, 0x10, 0x16, 0]);
        append_block(&mut frame, body.len(), 2, false, &body);
        append_block(&mut frame, 1, 0, false, b"A");
        let set_sequence_tables = [0, 1, 0x54, 0, 2, 0, 4];
        append_block(
            &mut frame,
            set_sequence_tables.len(),
            2,
            false,
            &set_sequence_tables,
        );
        let mut body = (3u32 | (4 << 4) | (1 << 14)).to_le_bytes()[..3].to_vec();
        body.extend([0x19, 0]);
        append_block(&mut frame, body.len(), 2, false, &body);
        let repeat_sequences = [0, 1, 0xfc, 4];
        append_block(
            &mut frame,
            repeat_sequences.len(),
            2,
            true,
            &repeat_sequences,
        );

        let payload = b"\0\x01\x01\0AAAA\x01\0\0\x01\x01\x01\x01";
        let header = FrameHeader::read(&frame).unwrap();
        assert_eq!(
            zstd::bulk::decompress(&frame, payload.len()).unwrap(),
            payload
        );
        assert_eq!(
            decode_frame(&frame, header, payload.len()).unwrap(),
            payload
        );
        verify_frame(&frame, header, payload).unwrap();
    }

    #[test]
    fn rejects_reserved_fields_and_blocks_outside_the_window() {
        let mut frame = [FRAME_MAGIC.as_slice(), &[0x08, 0]].concat();
        assert!(FrameHeader::read(&frame).is_err());
        frame[4] = 1;
        assert!(FrameHeader::read(&frame).is_err());
        frame[4] = 0;
        let header = FrameHeader::read(&frame).unwrap();
        let mut reserved_block = frame.clone();
        append_block(&mut reserved_block, 0, 3, true, &[]);
        assert!(frame_len(&reserved_block, header).is_err());
        append_block(&mut frame, 1025, 1, true, &[1]);
        assert!(frame_len(&frame, header).is_err());
    }
}
