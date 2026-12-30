//! Pure-Rust lossless optimizer for ordinary Brotli streams.
//!
//! Decodes a Brotli stream, re-encodes it with no larger decoding window, and verifies
//! byte-for-byte roundtrip equality before returning a strictly smaller result.

#![forbid(unsafe_code)]

mod bits;
mod block_split;
mod decode;
mod dictionary;
mod encode;
mod format;
mod matches;
mod prefix;
mod prefix_write;
mod zopfli;

use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Fast,
    Smart,
    Archive,
}

/// Losslessly recompresses a Brotli stream at `effort`, returning `Ok(Some(bytes))` only
/// when the verified output is strictly smaller than `source`.
pub fn recompress(source: &[u8], effort: Effort) -> io::Result<Option<Vec<u8>>> {
    let limit = match effort {
        Effort::Fast => 8 << 20,
        _ => 32 << 20,
    };
    let (payload, window) = decode::read(source, limit)?;
    if payload.is_empty()
        || (payload.len() >= 256 << 10 && source.len() >= payload.len() * 97 / 100)
    {
        return Ok(None);
    }
    let Some(candidate) = encode::write(&payload, window.min(24), source.len(), effort) else {
        return Ok(None);
    };
    decode::verify(&candidate, &payload, window)?;
    Ok(Some(candidate))
}

/// Decodes an ordinary Brotli stream with a maximum output byte limit, returning
/// `(decoded_bytes, window_bits)`.
pub fn decode_bounded(source: &[u8], limit: usize) -> io::Result<(Vec<u8>, u8)> {
    decode::read(source, limit)
}

/// Compresses `payload` into a verified Brotli stream strictly smaller than `max_bytes`,
/// or returns `Ok(None)` when compression does not fit under `max_bytes`.
pub fn compress_smaller_than(
    payload: &[u8],
    max_bytes: usize,
    effort: Effort,
) -> io::Result<Option<Vec<u8>>> {
    if payload.is_empty() || max_bytes == 0 {
        return Ok(None);
    }
    let window = 22;
    let Some(candidate) = encode::write(payload, window, max_bytes, effort) else {
        return Ok(None);
    };
    decode::verify(&candidate, payload, window)?;
    Ok(Some(candidate))
}

pub(crate) fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::brotli::enc::BrotliEncoderParams;

    fn reference_input(payload: &[u8], quality: i32, window: i32) -> Vec<u8> {
        let params = BrotliEncoderParams {
            quality,
            lgwin: window,
            ..Default::default()
        };
        let mut out = Vec::new();
        let mut reader = payload;
        ::brotli::BrotliCompress(&mut reader, &mut out, &params).unwrap();
        out
    }

    #[test]
    fn recompresses_fast_brotli_smaller_with_exact_roundtrip() {
        let mut payload = Vec::new();
        use std::io::Write;
        for index in 0..4000 {
            writeln!(payload, "row={index} group={} café date=2026-12-04", index % 73).unwrap();
        }
        let source = reference_input(&payload, 1, 20);
        let smaller = recompress(&source, Effort::Smart).unwrap().unwrap();
        assert!(smaller.len() < source.len());
        let (decoded, width) = decode_bounded(&smaller, payload.len()).unwrap();
        assert_eq!(decoded, payload);
        assert!(width <= 20);
    }

    #[test]
    fn compress_smaller_than_roundtrips_under_budget() {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"Tinyto EXIF metadata header\0");
        payload.extend(std::iter::repeat_n(0u8, 256));
        payload.extend_from_slice(b"FixtureArtist\0FixtureRights\0");
        let compressed = compress_smaller_than(&payload, payload.len() - 4, Effort::Smart)
            .unwrap()
            .expect("padded metadata should compress under budget");
        assert!(compressed.len() < payload.len() - 4);
        let (decoded, _) = decode_bounded(&compressed, payload.len()).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn exact_tree_cost_matches_serialized_codebook() {
        use crate::bits::Writer;
        use crate::prefix_write::{exact_byte_tree_cost, exact_tree_cost, Codebook};

        let mut state = 0x1234_5678u32;
        for active in [1usize, 2, 3, 4, 5, 17, 64, 200, 256] {
            let mut counts = [0u32; 256];
            for i in 0..active {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let sym = (i * 251) % 256;
                counts[sym] = (state % 500) + 1;
            }
            let cb = Codebook::from_byte_counts(&counts, 15);
            let mut w = Writer::default();
            cb.write(&mut w);
            let actual = w.bits() + cb.data_size(&counts);
            assert_eq!(exact_byte_tree_cost(&counts, 15), actual, "active={active}");
            assert_eq!(exact_tree_cost(&counts, 15), actual, "slice active={active}");
        }
    }

    #[test]
    fn multi_block_mixed_and_repetitive_roundtrip_strictly_smaller() {
        use std::io::Write;

        // Multi-block text (~600 KiB)
        let mut text = Vec::new();
        let mut s = 1u32;
        for i in 0..8000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let msg = match s % 4 {
                0 => "retrieved cached record from region",
                1 => "reloaded settings after config update",
                2 => "started local worker with fresh options",
                _ => "completed batch sync for tenant",
            };
            writeln!(text, "job={i} {msg} acct={} val={}", s % 997, s % 10000).unwrap();
        }
        let br_text = reference_input(&text, 1, 22);
        for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
            let out = recompress(&br_text, effort).unwrap().unwrap();
            assert!(out.len() < br_text.len());
            let (decoded, w) = decode_bounded(&out, text.len()).unwrap();
            assert_eq!(decoded, text);
            assert!(w <= 22);
        }

        // Mixed zero-padded binary (~256 KiB, exercises mixed_plan parallel join)
        let mut mixed = Vec::with_capacity(256 << 10);
        let mut st = 0x1234_5678u32;
        for i in 0..(256 << 10) {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            if i % 3 == 0 {
                mixed.push(0);
            } else if i % 16 < 6 {
                mixed.push((i % 64) as u8);
            } else {
                mixed.push((st & 0x3f) as u8);
            }
        }
        let br_mixed = reference_input(&mixed, 1, 20);
        let out_mixed = recompress(&br_mixed, Effort::Smart).unwrap().unwrap();
        assert!(out_mixed.len() < br_mixed.len());
        assert_eq!(decode_bounded(&out_mixed, mixed.len()).unwrap().0, mixed);

        // Long-run repetitive (~256 KiB)
        let mut rep = Vec::with_capacity(256 << 10);
        for i in 0..16 {
            rep.extend(std::iter::repeat_n((i % 5) as u8, 12000));
            rep.extend_from_slice(
                b"HEADER_BLOCK_DELIMITER_DATA_SECTION_0123456789\n"
                    .repeat(40)
                    .as_slice(),
            );
        }
        let br_rep = reference_input(&rep, 1, 20);
        let out_rep = recompress(&br_rep, Effort::Smart).unwrap().unwrap();
        assert!(out_rep.len() < br_rep.len());
        assert_eq!(decode_bounded(&out_rep, rep.len()).unwrap().0, rep);
    }

    #[test]
    fn static_dictionary_transforms_match_decoder() {
        let sample = b" The quick Brown Fox, in the middle of the world.com/index.html \
            UPPERCASE function(argument, parameter) testing running something with 'quotes' \
            and \"attributes\"=\"value\" from standard library.\n\treturn result;";
        let mut matches = Vec::new();
        let mut decoded = [0u8; 37];
        let mut total_found = 0usize;
        for pos in 0..sample.len() {
            matches.clear();
            dictionary::lookup_all(&sample[pos..], 0, &mut matches);
            for &(out_len, base_len, word_id) in &matches {
                let got_len = dictionary::word(base_len, word_id, &mut decoded).unwrap();
                assert_eq!(got_len, out_len, "length mismatch at pos={pos}");
                assert_eq!(
                    &decoded[..got_len],
                    &sample[pos..pos + out_len],
                    "content mismatch at pos={pos} base_len={base_len} word_id={word_id}"
                );
                total_found += 1;
            }
        }
        assert!(total_found > 50, "expected rich transformed dictionary matches, got {total_found}");
    }

    #[test]
    fn narrow_windows_and_heterogeneous_sections_roundtrip() {
        // Heterogeneous payload: ASCII text + zero-padded region + structured 4-byte-aligned binary.
        let mut payload = Vec::with_capacity(96 << 10);
        for i in 0..400 {
            payload.extend_from_slice(
                format!("pub fn compute_item_{}(x: usize) -> usize {{ x + {} }}\n", i % 17, i % 9)
                    .as_bytes(),
            );
        }
        payload.extend(std::iter::repeat_n(0u8, 8192));
        let mut st = 0x9e37_79b9u32;
        for i in 0..16384u32 {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            let instr: u32 = match i % 5 {
                0 => 0x9100_0000 | ((i % 31) << 5),
                1 => 0xf940_0000 | ((st & 0x3f) << 10),
                2 => 0xaa00_03e0 | (i & 31),
                3 => 0xd65f_03c0,
                _ => st & 0x00ff_00ff,
            };
            payload.extend_from_slice(&instr.to_le_bytes());
        }

        for window in [10, 14, 16, 18] {
            let source = reference_input(&payload, 1, window);
            let (_, src_window) = decode_bounded(&source, payload.len()).unwrap();
            for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
                if let Some(out) = recompress(&source, effort).unwrap() {
                    assert!(out.len() < source.len());
                    let (decoded, width) = decode_bounded(&out, payload.len()).unwrap();
                    assert_eq!(decoded, payload);
                    assert!(width <= src_window);
                    let mut ref_dec = Vec::with_capacity(payload.len());
                    ::brotli::BrotliDecompress(&mut out.as_slice(), &mut ref_dec).unwrap();
                    assert_eq!(ref_dec, payload);
                }
            }
        }
    }
}
