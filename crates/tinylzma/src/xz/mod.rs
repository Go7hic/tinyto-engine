//! Native XZ framing and LZMA2 recoding.

mod format;

use std::io;

use crate::lzma::{self, recode, Effort};
use format::{Block, Record};

impl Effort {
    fn input_dictionary_limit(self, multiblock: bool) -> usize {
        match self {
            Self::Fast => 1 << 20,
            Self::Archive if multiblock => 8 << 20,
            Self::Smart | Self::Archive => 4 << 20,
        }
    }
}

pub struct Outcome {
    pub bytes: Vec<u8>,
    pub streams: usize,
    pub smaller: usize,
}

pub fn recompress(source: &[u8], effort: Effort) -> io::Result<Option<Outcome>> {
    let mut budget = effort.decoded_limit();
    let streams = format::streams(source)?;
    let mut files = Vec::with_capacity(streams.len());
    let mut any_eligible = false;
    for stream in &streams {
        let mut remaining = stream.blocks;
        let mut blocks = Vec::with_capacity(stream.records.len());
        for &record in &stream.records {
            budget = budget
                .checked_sub(record.decoded)
                .ok_or_else(|| invalid("decoded XZ data exceeds the preset limit"))?;
            let block = Block::read(&mut remaining, record, stream.check)?;
            any_eligible |= eligible(
                &block,
                record,
                effort.input_dictionary_limit(stream.records.len() > 1),
            );
            blocks.push((block, record));
        }
        files.push(blocks);
    }
    if !any_eligible {
        return Ok(None);
    }

    let process_stream =
        |(stream, blocks): (&format::Stream<'_>, &Vec<(Block<'_>, Record)>)| -> io::Result<(Option<Vec<u8>>, bool)> {
            let mut output = stream.header.to_vec();
            let mut index = Vec::with_capacity(blocks.len());
            let input_dictionary_limit = effort.input_dictionary_limit(blocks.len() > 1);
            let can_share_history = effort != Effort::Fast
                && blocks.len() > 1
                && blocks
                    .iter()
                    .any(|(block, record)| eligible(block, *record, input_dictionary_limit))
                && blocks.iter().all(|(block, _)| {
                    block.dictionary <= input_dictionary_limit && block.delta_distance.is_none()
                });
            if can_share_history {
                if let Some((encoded, record)) = join_blocks(blocks, stream.check, effort)? {
                    output.extend_from_slice(&encoded);
                    index.push(record);
                }
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                let candidates: Vec<Option<(Vec<u8>, Record)>> = if blocks.len() > 1 {
                    use rayon::prelude::*;
                    blocks
                        .par_iter()
                        .map(|(block, record)| {
                            process_block(block, *record, stream.check, input_dictionary_limit, effort)
                        })
                        .collect::<io::Result<Vec<_>>>()?
                } else {
                    blocks
                        .iter()
                        .map(|(block, record)| {
                            process_block(block, *record, stream.check, input_dictionary_limit, effort)
                        })
                        .collect::<io::Result<Vec<_>>>()?
                };
                #[cfg(target_arch = "wasm32")]
                let candidates: Vec<Option<(Vec<u8>, Record)>> = blocks
                    .iter()
                    .map(|(block, record)| {
                        process_block(block, *record, stream.check, input_dictionary_limit, effort)
                    })
                    .collect::<io::Result<Vec<_>>>()?;

                for ((block, record), candidate) in blocks.iter().zip(candidates) {
                    if let Some((encoded, new_record)) = candidate {
                        output.extend_from_slice(&encoded);
                        index.push(new_record);
                    } else {
                        output.extend_from_slice(block.source);
                        index.push(*record);
                    }
                }
            }
            if index.is_empty() {
                return Ok((None, false));
            }
            format::finish_stream(&mut output, &index, &stream.header[6..8], stream.padding);
            let minimum = (stream.source.len() / 100).max(256);
            if output.len() + minimum <= stream.source.len() {
                Ok((Some(output), true))
            } else {
                Ok((None, false))
            }
        };

    #[cfg(not(target_arch = "wasm32"))]
    let stream_results: Vec<(Option<Vec<u8>>, bool)> = if streams.len() > 1 {
        use rayon::prelude::*;
        streams
            .par_iter()
            .zip(&files)
            .map(process_stream)
            .collect::<io::Result<Vec<_>>>()?
    } else {
        streams
            .iter()
            .zip(&files)
            .map(process_stream)
            .collect::<io::Result<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let stream_results: Vec<(Option<Vec<u8>>, bool)> = streams
        .iter()
        .zip(&files)
        .map(process_stream)
        .collect::<io::Result<Vec<_>>>()?;

    let mut bytes = Vec::new();
    let mut smaller = 0;
    for (stream, (rewritten, shrank)) in streams.iter().zip(stream_results) {
        if let Some(output) = rewritten {
            bytes.extend_from_slice(&output);
            if shrank {
                smaller += 1;
            }
        } else {
            bytes.extend_from_slice(stream.source);
        }
    }
    Ok((smaller > 0).then_some(Outcome {
        bytes,
        streams: streams.len(),
        smaller,
    }))
}

fn process_block(
    block: &Block<'_>,
    record: Record,
    check: format::Check,
    input_dictionary_limit: usize,
    effort: Effort,
) -> io::Result<Option<(Vec<u8>, Record)>> {
    let is_eligible = eligible(block, record, input_dictionary_limit);
    let payload = read_block(block, record, check, is_eligible)?;
    if !is_eligible {
        return Ok(None);
    }
    Ok(
        recode(&payload, block.encoded.len(), block.dictionary, effort)?
            .map(|(bytes, dictionary)| {
                block.write(&bytes, record.decoded, dictionary, block.integrity)
            })
            .filter(|(bytes, _)| bytes.len() < block.source.len()),
    )
}

fn eligible(block: &Block<'_>, record: Record, dictionary_limit: usize) -> bool {
    block.dictionary <= dictionary_limit
        && record.decoded >= 8 << 10
        && block.encoded.len() < record.decoded * 97 / 100
}

fn read_block(
    block: &Block<'_>,
    record: Record,
    check: format::Check,
    collect: bool,
) -> io::Result<lzma::Payload> {
    let mut payload = lzma::decode(block.encoded, record.decoded, block.dictionary, collect)?;
    if let Some(distance) = block.delta_distance.filter(|_| check.size() != 0) {
        let distance = usize::from(distance);
        // XZ checksums cover the bytes before the Delta filter. Restore those bytes in
        // place, then restore the filtered bytes so the saved LZMA2 tokens still match.
        for i in distance..payload.bytes.len() {
            payload.bytes[i] = payload.bytes[i].wrapping_add(payload.bytes[i - distance]);
        }
        check.verify(&payload.bytes, block.integrity)?;
        for i in (distance..payload.bytes.len()).rev() {
            payload.bytes[i] = payload.bytes[i].wrapping_sub(payload.bytes[i - distance]);
        }
        return Ok(payload);
    }
    check.verify(&payload.bytes, block.integrity)?;
    Ok(payload)
}

fn join_blocks(
    blocks: &[(Block<'_>, Record)],
    check: format::Check,
    effort: Effort,
) -> io::Result<Option<(Vec<u8>, Record)>> {
    let decoded_size = blocks.iter().map(|(_, record)| record.decoded).sum();
    let encoded_size = blocks.iter().map(|(block, _)| block.encoded.len()).sum();
    let mut combined = lzma::Payload {
        bytes: Vec::with_capacity(decoded_size),
        tokens: Vec::new(),
        first_properties: None,
    };
    #[cfg(not(target_arch = "wasm32"))]
    let payloads: Vec<lzma::Payload> = {
        use rayon::prelude::*;
        blocks
            .par_iter()
            .map(|(block, record)| read_block(block, *record, check, true))
            .collect::<io::Result<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let payloads: Vec<lzma::Payload> = blocks
        .iter()
        .map(|(block, record)| read_block(block, *record, check, true))
        .collect::<io::Result<Vec<_>>>()?;

    let mut dictionary = 0;
    for ((block, _), payload) in blocks.iter().zip(payloads) {
        if payload.tokens.len() > lzma::MAX_TOKENS - combined.tokens.len() {
            return Err(invalid("joined XZ block exceeds the token budget"));
        }
        combined.first_properties = combined.first_properties.or(payload.first_properties);
        combined.bytes.extend_from_slice(&payload.bytes);
        combined.tokens.extend(payload.tokens);
        dictionary = dictionary.max(block.dictionary);
    }
    let Some((encoded, dictionary)) = recode(&combined, encoded_size, dictionary, effort)? else {
        return Ok(None);
    };
    let integrity = check.calculate(&combined.bytes);
    Ok(Some(blocks[0].0.write(
        &encoded,
        decoded_size,
        dictionary,
        &integrity[..check.size()],
    )))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn take<'a>(input: &mut &'a [u8], size: usize) -> io::Result<&'a [u8]> {
    let (bytes, remaining) = input
        .split_at_checked(size)
        .ok_or_else(|| invalid("truncated XZ data"))?;
    *input = remaining;
    Ok(bytes)
}

fn take_byte(input: &mut &[u8]) -> io::Result<u8> {
    Ok(take(input, 1)?[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc::crc32;

    fn build_multiblock_xz(chunks: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![0xfd, b'7', b'z', b'X', b'Z', 0, 0, 1];
        out.extend_from_slice(&crc32(&out[6..8]).to_le_bytes());
        let mut records = Vec::new();
        let dict_prop = lzma::dictionary_property(64 << 10);
        let dict = lzma::dictionary_size(dict_prop).unwrap();
        for chunk in chunks {
            let encoded = lzma::encode_header(chunk, dict).unwrap();
            let mut block = vec![0u8, 0, 0x21, 1, dict_prop];
            while block.len() % 4 != 0 {
                block.push(0);
            }
            block[0] = (block.len() / 4) as u8;
            let hcrc = crc32(&block);
            block.extend_from_slice(&hcrc.to_le_bytes());
            block.extend_from_slice(&encoded);
            let unpadded = block.len() + 4;
            while block.len() % 4 != 0 {
                block.push(0);
            }
            block.extend_from_slice(&crc32(chunk).to_le_bytes());
            out.extend_from_slice(&block);
            // Parse back to grab exact Record via format::streams later; use helper:
            records.push((unpadded, chunk.len()));
        }
        // Append index + footer matching format::finish_stream
        let start = out.len();
        out.push(0);
        put_vli(&mut out, records.len());
        for (unpadded, decoded) in records {
            put_vli(&mut out, unpadded);
            put_vli(&mut out, decoded);
        }
        while out.len() % 4 != 0 {
            out.push(0);
        }
        let icrc = crc32(&out[start..]);
        out.extend_from_slice(&icrc.to_le_bytes());
        let backward = ((out.len() - start) / 4 - 1) as u32;
        let mut footer = [0u8; 12];
        footer[4..8].copy_from_slice(&backward.to_le_bytes());
        footer[8..10].copy_from_slice(&[0, 1]);
        footer[10..12].copy_from_slice(b"YZ");
        let fcrc = crc32(&footer[4..10]);
        footer[..4].copy_from_slice(&fcrc.to_le_bytes());
        out.extend_from_slice(&footer);
        out
    }

    fn put_vli(output: &mut Vec<u8>, mut value: usize) {
        while value >= 128 {
            output.push((value as u8 & 127) | 128);
            value >>= 7;
        }
        output.push(value as u8);
    }

    fn decode_all_xz(source: &[u8]) -> Vec<u8> {
        let streams = format::streams(source).unwrap();
        let mut out = Vec::new();
        for stream in &streams {
            let mut rem = stream.blocks;
            for &record in &stream.records {
                let block = Block::read(&mut rem, record, stream.check).unwrap();
                let payload = read_block(&block, record, stream.check, false).unwrap();
                out.extend_from_slice(&payload.bytes);
            }
        }
        out
    }

    #[test]
    fn multiblock_xz_recompress_roundtrip() {
        let chunks: Vec<Vec<u8>> = (0..4usize)
            .map(|b| {
                let mut v = Vec::with_capacity(48 << 10);
                for i in 0..1200u32 {
                    v.extend_from_slice(
                        format!("block-{b}-row-{i:04}: shared_text_pattern_{:02}\n", i % 53)
                            .as_bytes(),
                    );
                }
                v
            })
            .collect();
        let expected: Vec<u8> = chunks.iter().flatten().copied().collect();
        let xz = build_multiblock_xz(&chunks);
        assert_eq!(decode_all_xz(&xz), expected);

        for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
            if let Some(outcome) = recompress(&xz, effort).unwrap() {
                assert!(outcome.bytes.len() < xz.len());
                assert_eq!(decode_all_xz(&outcome.bytes), expected);
            }
        }
    }
}
