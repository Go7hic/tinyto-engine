//! Native LZMA building blocks shared by the XZ and 7z containers.

mod lzma2;
mod matches;
mod model;
mod range;
mod raw;

use std::io;

pub use lzma2::{decode, decode_lzma1, Payload, MAX_TOKENS};
use model::Properties;

pub(super) fn dictionary_size(property: u8) -> Option<usize> {
    match property {
        0..=39 => Some((2 + usize::from(property & 1)) << (property / 2 + 11)),
        40 => Some(u32::MAX as usize),
        _ => None,
    }
}

pub(super) fn dictionary_property(size: usize) -> u8 {
    (0..=40)
        .find(|&property| dictionary_size(property).unwrap() >= size)
        .unwrap_or(40)
}

pub(super) fn payload_from_bytes(
    bytes: Vec<u8>,
    dictionary: usize,
    effort: Effort,
) -> io::Result<Payload> {
    let tokens = raw::tokens(&bytes, dictionary, effort)?;
    Ok(Payload {
        bytes,
        tokens,
        first_properties: Some(Properties::new(3, 0, 2)),
    })
}

pub(super) fn encode_header(bytes: &[u8], dictionary: usize) -> io::Result<Vec<u8>> {
    let tokens = raw::tokens(bytes, dictionary, Effort::Fast)?;
    let encoded = lzma2::encode(bytes, &tokens, Properties::new(3, 0, 0), true)?;
    if lzma2::decode(&encoded, bytes.len(), dictionary, false)?.bytes != bytes {
        return Err(invalid("reencoded LZMA2 header differs from the source"));
    }
    Ok(encoded)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Fast,
    Smart,
    Archive,
}

impl Effort {
    pub fn decoded_limit(self) -> usize {
        match self {
            Self::Fast => 8 << 20,
            Self::Smart => 32 << 20,
            Self::Archive => 64 << 20,
        }
    }

    fn search_limit(self) -> usize {
        match self {
            Self::Fast => 8 << 20,
            Self::Smart => 32 << 20,
            Self::Archive => 64 << 20,
        }
    }
}

const CONTEXTS: [Properties; 6] = [
    Properties::new(3, 0, 0),
    Properties::new(4, 0, 0),
    Properties::new(3, 0, 1),
    Properties::new(4, 0, 2),
    Properties::new(2, 1, 1),
    Properties::new(2, 2, 2),
];

pub fn recode(
    payload: &lzma2::Payload,
    original_size: usize,
    dictionary: usize,
    effort: Effort,
) -> io::Result<Option<(Vec<u8>, usize)>> {
    let Some(original) = payload.first_properties else {
        return Ok(None);
    };
    let candidates = match effort {
        Effort::Fast => &CONTEXTS[..1],
        Effort::Smart => &CONTEXTS[..4],
        Effort::Archive => &CONTEXTS[..],
    };
    let mut sample_size = 0;
    let sample_tokens = payload
        .tokens
        .iter()
        .take_while(|token| {
            sample_size += token.len();
            sample_size <= 192 << 10
        })
        .count();
    let sample = &payload.tokens[..sample_tokens];
    let props_list: Vec<Properties> = std::iter::once(original)
        .chain(candidates.iter().copied().filter(|p| *p != original))
        .collect();

    #[cfg(not(target_arch = "wasm32"))]
    let (mut ranked, refined) = {
        use rayon::prelude::*;
        let (ranked, refined) = rayon::join(
            || {
                props_list
                    .par_iter()
                    .map(|&properties| {
                        Ok((
                            lzma2::encode(&payload.bytes, sample, properties, false)?.len(),
                            properties,
                        ))
                    })
                    .collect::<io::Result<Vec<_>>>()
            },
            || {
                matches::refine(
                    &payload.bytes,
                    &payload.tokens,
                    effort.search_limit(),
                    dictionary,
                )
            },
        );
        (ranked?, refined)
    };

    #[cfg(target_arch = "wasm32")]
    let (mut ranked, refined) = {
        let mut ranked = Vec::with_capacity(props_list.len());
        for properties in props_list {
            ranked.push((
                lzma2::encode(&payload.bytes, sample, properties, false)?.len(),
                properties,
            ));
        }
        let refined = matches::refine(
            &payload.bytes,
            &payload.tokens,
            effort.search_limit(),
            dictionary,
        );
        (ranked, refined)
    };

    ranked.sort_by_key(|&(size, _)| size);
    let properties = ranked[0].1;
    let (tokens, refined_dictionary) = refined
        .as_ref()
        .map(|candidate| (candidate.tokens.as_slice(), candidate.dictionary))
        .unwrap_or((&payload.tokens, dictionary));

    let mut trials = Vec::with_capacity(3);
    trials.push((tokens, properties, refined_dictionary));
    if effort == Effort::Archive && dictionary <= 4 << 20 && payload.bytes.len() <= 2 << 20 {
        if let Some(&(_, alt_props)) = ranked.get(1) {
            trials.push((tokens, alt_props, refined_dictionary));
        }
        if refined.is_some() {
            trials.push((payload.tokens.as_slice(), properties, dictionary));
        }
    }

    let (encoded, best_dictionary) = if trials.len() == 1 {
        let (toks, props, dict) = trials[0];
        (lzma2::encode(&payload.bytes, toks, props, true)?, dict)
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        let results: Vec<(Vec<u8>, usize)> = {
            use rayon::prelude::*;
            trials
                .par_iter()
                .map(|&(toks, props, dict)| {
                    Ok((lzma2::encode(&payload.bytes, toks, props, true)?, dict))
                })
                .collect::<io::Result<Vec<_>>>()?
        };
        #[cfg(target_arch = "wasm32")]
        let results: Vec<(Vec<u8>, usize)> = trials
            .iter()
            .map(|&(toks, props, dict)| {
                Ok((lzma2::encode(&payload.bytes, toks, props, true)?, dict))
            })
            .collect::<io::Result<Vec<_>>>()?;

        let mut iter = results.into_iter();
        let (mut best_bytes, mut best_dict) = iter.next().unwrap();
        for (trial_bytes, trial_dict) in iter {
            if trial_bytes.len() < best_bytes.len() {
                best_bytes = trial_bytes;
                best_dict = trial_dict;
            }
        }
        (best_bytes, best_dict)
    };
    if encoded.len() >= original_size {
        return Ok(None);
    }
    let roundtrip = lzma2::decode(&encoded, payload.bytes.len(), best_dictionary, false)?;
    if roundtrip.bytes != payload.bytes {
        return Err(invalid("reencoded LZMA2 did not match the source bytes"));
    }
    Ok(Some((encoded, best_dictionary)))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn take<'a>(input: &mut &'a [u8], size: usize) -> io::Result<&'a [u8]> {
    let (bytes, remaining) = input
        .split_at_checked(size)
        .ok_or_else(|| invalid("truncated LZMA data"))?;
    *input = remaining;
    Ok(bytes)
}

fn take_byte(input: &mut &[u8]) -> io::Result<u8> {
    Ok(take(input, 1)?[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_payload(len: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(len);
        let mut i = 0u32;
        while data.len() < len {
            let line = format!(
                "entry-{:06}: payload_key_{:03} value={:08x} repeat_block_alpha_beta_gamma\n",
                i,
                i % 131,
                i.wrapping_mul(2654435761)
            );
            let remain = len - data.len();
            data.extend_from_slice(&line.as_bytes()[..remain.min(line.len())]);
            i += 1;
        }
        data
    }

    #[test]
    fn lzma2_encode_decode_and_recode_all_efforts_roundtrip() {
        let data = sample_payload(160 << 10);
        let dict = 256 << 10;
        let payload = payload_from_bytes(data.clone(), dict, Effort::Fast).unwrap();
        let initial = lzma2::encode(&payload.bytes, &payload.tokens, Properties::new(3, 0, 2), false)
            .unwrap();
        let decoded = lzma2::decode(&initial, data.len(), dict, true).unwrap();
        assert_eq!(decoded.bytes, data);

        // Truncated input must return an error cleanly.
        assert!(lzma2::decode(&initial[..initial.len() - 5], data.len(), dict, false).is_err());

        for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
            // Use generous original_size so recode always emits and verifies its roundtrip.
            let (recoded, new_dict) =
                recode(&decoded, initial.len() + 4096, dict, effort)
                    .unwrap()
                    .unwrap();
            let check = lzma2::decode(&recoded, data.len(), new_dict, false).unwrap();
            assert_eq!(check.bytes, data);
        }
    }
}
