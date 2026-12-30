//! Pure-Rust bounded lossless recompression of ordinary Zstandard frames.

#![forbid(unsafe_code)]

mod framing;
mod native;

use std::io;

const FRAME_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECODED_BYTES: usize = 128 * 1024 * 1024;
const MAX_FRAMES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Fast,
    Smart,
    Archive,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recompressed {
    pub bytes: Vec<u8>,
    pub frames: usize,
    pub smaller: usize,
}

/// Losslessly recompresses ordinary Zstandard frames at `effort`, preserving content sizes,
/// checksums, and original decoder window caps.
pub fn recompress(source: &[u8], effort: Effort) -> io::Result<Option<Recompressed>> {
    let frames = read_frames(source)?;

    #[cfg(not(target_arch = "wasm32"))]
    if frames.len() > 1 {
        return recompress_parallel(&frames, effort, MAX_DECODED_BYTES);
    }

    recompress_serial(&frames, effort, MAX_DECODED_BYTES)
}

fn recompress_serial(
    frames: &[(&[u8], FrameHeader)],
    effort: Effort,
    decoded_limit: usize,
) -> io::Result<Option<Recompressed>> {
    let mut decoded_bytes = 0;
    let mut smaller = 0;
    let mut output = Vec::with_capacity(frames.iter().map(|(frame, _)| frame.len()).sum());
    for &(frame, header) in frames {
        let limit = (decoded_limit - decoded_bytes).min(MAX_FRAME_BYTES);
        let capacity = match header.size {
            Some(size) if size > limit as u64 => {
                return Err(invalid("decoded size exceeds the recompression limit"));
            }
            Some(size) => size as usize,
            None => limit,
        };
        let payload = framing::decode_frame(frame, header, capacity)?;
        decoded_bytes += payload.len();

        match recompress_frame(frame, header, &payload, effort)? {
            Some(candidate) => {
                smaller += 1;
                output.extend_from_slice(&candidate);
            }
            None => output.extend_from_slice(frame),
        }
    }
    Ok((smaller != 0).then_some(Recompressed {
        bytes: output,
        frames: frames.len(),
        smaller,
    }))
}

fn recompress_frame(
    frame: &[u8],
    header: FrameHeader,
    payload: &[u8],
    effort: Effort,
) -> io::Result<Option<Vec<u8>>> {
    let candidate =
        native::encode(frame, header, payload, effort).filter(|bytes| bytes.len() < frame.len());
    if let Some(ref bytes) = candidate {
        verify_candidate(frame, header, bytes, payload)?;
    }
    Ok(candidate)
}

fn verify_candidate(
    frame: &[u8],
    header: FrameHeader,
    candidate: &[u8],
    payload: &[u8],
) -> io::Result<()> {
    let new_header = FrameHeader::read(candidate)?;
    if new_header.size != header.size
        || new_header.window > header.window
        || new_header.checksum != header.checksum
        || (header.checksum && candidate[candidate.len() - 4..] != frame[frame.len() - 4..])
    {
        return Err(invalid("recompressed frame header differs from source"));
    }
    // `decode_frame` already validated `xxh64(payload) == frame_checksum`, and we just checked
    // `candidate_checksum == frame_checksum`, so verifying byte-for-byte decoded equality against
    // `payload` proves the checksum matches without hashing `payload` a second time.
    framing::verify_frame_unchecked_checksum(candidate, new_header, payload)
}

#[cfg(not(target_arch = "wasm32"))]
fn recompress_parallel(
    frames: &[(&[u8], FrameHeader)],
    effort: Effort,
    decoded_limit: usize,
) -> io::Result<Option<Recompressed>> {
    use rayon::prelude::*;

    // Fail fast if declared frame sizes already exceed limits.
    let mut known_total = 0u64;
    for &(_, header) in frames {
        if let Some(size) = header.size {
            if size > MAX_FRAME_BYTES as u64 {
                return Err(invalid("decoded size exceeds the recompression limit"));
            }
            known_total = known_total.saturating_add(size);
            if known_total > decoded_limit as u64 {
                return Err(invalid("decoded size exceeds the recompression limit"));
            }
        }
    }

    // Reserve declared sizes up front. Workers for unknown-size frames share the
    // remaining decoded-byte budget and reserve each block's upper bound before decoding.
    let unknown_limit = decoded_limit - known_total as usize;
    let unknown_budget = framing::SharedBudget::new(unknown_limit);
    let results: Vec<io::Result<(usize, Option<Vec<u8>>)>> = frames
        .par_iter()
        .map(|&(frame, header)| {
            if unknown_budget.reservation_failed() {
                return Err(invalid("parallel decode reservation unavailable"));
            }
            let payload = match header.size {
                Some(size) => {
                    // Already reserved in `known_total`.
                    framing::decode_frame(frame, header, size as usize)?
                }
                None => framing::decode_frame_with_budget(
                    frame,
                    header,
                    unknown_limit.min(MAX_FRAME_BYTES),
                    Some(&unknown_budget),
                )?,
            };

            let candidate = recompress_frame(frame, header, &payload, effort)?;
            Ok((payload.len(), candidate))
        })
        .collect();

    if unknown_budget.reservation_failed() {
        // A block's upper bound can exceed the remaining budget even when its
        // actual output fits. Retry after all workers have released their buffers.
        drop(results);
        return recompress_serial(frames, effort, decoded_limit);
    }

    let mut exact_decoded = 0usize;
    let mut smaller = 0usize;
    let mut out_len = 0usize;
    let mut winners: Vec<Option<Vec<u8>>> = Vec::with_capacity(frames.len());
    for (res, &(frame, _)) in results.into_iter().zip(frames) {
        let (decoded_len, cand) = res?;
        exact_decoded = exact_decoded.saturating_add(decoded_len);
        if exact_decoded > decoded_limit {
            return Err(invalid("decoded size exceeds the recompression limit"));
        }
        if let Some(ref bytes) = cand {
            smaller += 1;
            out_len += bytes.len();
        } else {
            out_len += frame.len();
        }
        winners.push(cand);
    }

    if smaller == 0 {
        return Ok(None);
    }
    let mut output = Vec::with_capacity(out_len);
    for (cand, &(frame, _)) in winners.into_iter().zip(frames) {
        match cand {
            Some(bytes) => output.extend_from_slice(&bytes),
            None => output.extend_from_slice(frame),
        }
    }
    Ok(Some(Recompressed {
        bytes: output,
        frames: frames.len(),
        smaller,
    }))
}

#[derive(Clone, Copy)]
pub(crate) struct FrameHeader {
    pub(crate) size: Option<u64>,
    pub(crate) window: u64,
    pub(crate) checksum: bool,
    pub(crate) header_len: usize,
}

fn read_frames(mut source: &[u8]) -> io::Result<Vec<(&[u8], FrameHeader)>> {
    if source.is_empty() {
        return Err(invalid("empty Zstandard input"));
    }
    let mut frames = Vec::new();
    while !source.is_empty() {
        if frames.len() == MAX_FRAMES {
            return Err(invalid("too many Zstandard frames"));
        }
        let header = FrameHeader::read(source)?;
        let len = framing::frame_len(source, header)?;
        let (frame, remaining) = source
            .split_at_checked(len)
            .filter(|(frame, _)| !frame.is_empty())
            .ok_or_else(|| invalid("invalid Zstandard frame length"))?;
        frames.push((frame, header));
        source = remaining;
    }
    Ok(frames)
}

pub(crate) fn invalid(detail: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use zstd::zstd_safe::CParameter;

    fn make_zst(data: &[u8], level: i32, checksum: bool, content_size: bool) -> Vec<u8> {
        let mut comp = zstd::bulk::Compressor::new(level).unwrap();
        comp.set_parameter(CParameter::ChecksumFlag(checksum))
            .unwrap();
        comp.set_parameter(CParameter::ContentSizeFlag(content_size))
            .unwrap();
        comp.compress(data).unwrap()
    }

    #[test]
    fn recompresses_multi_frame_and_multi_block_losslessly() {
        let mut text = String::new();
        let mut s = 1u32;
        for i in 0..10_000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let msg = match s % 4 {
                0 => "retrieved cached record from region",
                1 => "reloaded settings after config update",
                2 => "started local worker with fresh options",
                _ => "completed batch sync for tenant",
            };
            writeln!(&mut text, "job={i} {msg} acct={} val={}", s % 997, s % 10000).unwrap();
        }
        let bytes = text.as_bytes();

        // Multi-frame stream with mixed checksum/content-size flags (exercises parallel frames).
        let mut multi = Vec::new();
        let mut expected = Vec::new();
        for f in 0..6 {
            let start = (f * 31_000) % (bytes.len() - 60_000);
            let slice = &bytes[start..start + 60_000];
            expected.extend_from_slice(slice);
            multi.extend_from_slice(&make_zst(slice, -5, f % 2 == 0, f % 3 != 0));
        }
        let rec = recompress(&multi, Effort::Smart).unwrap().unwrap();
        assert_eq!(rec.frames, 6);
        assert_eq!(rec.smaller, 6);
        assert!(rec.bytes.len() < multi.len());
        assert_eq!(zstd::stream::decode_all(&rec.bytes[..]).unwrap(), expected);

        // Single multi-block frame across all efforts.
        let big = &bytes[..bytes.len().min(600_000)];
        let zbig = make_zst(big, -5, true, true);
        for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
            let rec = recompress(&zbig, effort).unwrap().unwrap();
            assert_eq!(rec.frames, 1);
            assert_eq!(rec.smaller, 1);
            assert!(rec.bytes.len() < zbig.len());
            assert_eq!(zstd::stream::decode_all(&rec.bytes[..]).unwrap(), big);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parallel_unknown_size_frames_decode_at_the_exact_size_limit() {
        let mut logs = String::new();
        for i in 0..3_000 {
            writeln!(logs, "record={i:05} region={} status=completed", i % 97).unwrap();
        }
        let expected = &logs.as_bytes()[..96_000];
        let mut stream = make_zst(&expected[..48_000], -5, true, false);
        stream.extend(make_zst(&expected[48_000..], -5, true, false));
        let frames = read_frames(&stream).unwrap();
        assert_eq!(frames.len(), 2);
        assert!(frames.iter().all(|(_, header)| header.size.is_none()));

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let serial = recompress_serial(&frames, Effort::Smart, expected.len())
                .unwrap()
                .unwrap();
            for _ in 0..16 {
                let parallel = recompress_parallel(&frames, Effort::Smart, expected.len())
                    .unwrap()
                    .unwrap();
                assert_eq!(parallel, serial);
            }
            assert_eq!(
                zstd::stream::decode_all(&serial.bytes[..]).unwrap(),
                expected
            );
            assert!(recompress_parallel(&frames, Effort::Smart, expected.len() - 1).is_err());
        });
    }

    #[test]
    fn undeclared_size_multi_frame_bomb_respects_shared_budget() {
        // 8 frames x 24 MiB of zeros (192 MiB total > 128 MiB MAX_DECODED_BYTES), none declaring
        // content size: shared block-level budget must reject without letting every worker inflate
        // its full frame independently.
        let zeros = vec![0u8; 24 << 20];
        let one_frame = make_zst(&zeros, 1, false, false);
        let mut bomb = Vec::with_capacity(one_frame.len() * 8);
        for _ in 0..8 {
            bomb.extend_from_slice(&one_frame);
        }
        let err = recompress(&bomb, Effort::Smart)
            .err()
            .expect("must reject decoded size over MAX_DECODED_BYTES");
        assert!(err.to_string().contains("recompression limit"), "{err}");
    }

    #[test]
    fn optimal_encoder_handles_edge_cases_and_window_caps() {
        use std::io::Write as _;
        // Tiny payloads (0..=64 bytes), pure RLE, incompressible random, and heterogeneous blocks.
        let mut rng = 0x9e37_79b9u32;
        let mut next_u8 = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng >> 24) as u8
        };

        for len in [0usize, 1, 2, 3, 4, 7, 15, 31, 32, 64, 1024] {
            let data: Vec<u8> = (0..len).map(|i| (i % 7) as u8).collect();
            let zst = make_zst(&data, 1, true, true);
            for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
                if let Some(rec) = recompress(&zst, effort).unwrap() {
                    assert!(rec.bytes.len() < zst.len());
                    assert_eq!(zstd::stream::decode_all(&rec.bytes[..]).unwrap(), data);
                }
            }
        }

        // Heterogeneous multi-block payload: text + zeros + structured binary + random tail.
        let mut mixed = Vec::with_capacity(300_000);
        for i in 0..2_000 {
            writeln!(
                &mut mixed,
                "entry={i:04} module=tinyzstd::opt status=ok ratio={}",
                i % 37
            )
            .unwrap();
        }
        mixed.resize(mixed.len() + 40_000, 0x00);
        for i in 0..60_000usize {
            let word = ((i / 4) % 97) as u32 * 0x0104_0201;
            mixed.push((word >> ((i % 4) * 8)) as u8);
        }
        for _ in 0..40_000 {
            mixed.push(next_u8());
        }
        for i in 0..2_000 {
            writeln!(&mut mixed, "tail_row={i:04} kind=verify ok=true").unwrap();
        }

        // Test both normal window and tight 4 KiB window cap.
        for window_log in [None, Some(12u32)] {
            let mut comp = zstd::bulk::Compressor::new(1).unwrap();
            comp.set_parameter(CParameter::ChecksumFlag(true)).unwrap();
            comp.set_parameter(CParameter::ContentSizeFlag(true))
                .unwrap();
            if let Some(wlog) = window_log {
                comp.set_parameter(CParameter::WindowLog(wlog)).unwrap();
            }
            let zst = comp.compress(&mixed).unwrap();
            let orig_hdr = FrameHeader::read(&zst).unwrap();
            for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
                let rec = recompress(&zst, effort).unwrap();
                if effort != Effort::Fast {
                    assert!(rec.is_some(), "expected {effort:?} to beat zstd level 1 (wlog={window_log:?})");
                }
                if let Some(rec) = rec {
                    assert!(rec.bytes.len() < zst.len());
                    let new_hdr = FrameHeader::read(&rec.bytes).unwrap();
                    assert!(new_hdr.window <= orig_hdr.window);
                    assert_eq!(new_hdr.size, orig_hdr.size);
                    assert_eq!(new_hdr.checksum, orig_hdr.checksum);
                    assert_eq!(zstd::stream::decode_all(&rec.bytes[..]).unwrap(), mixed);
                }
            }
        }
    }
}
