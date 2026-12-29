use std::{borrow::Cow, io};

#[path = "format.rs"]
mod format;

use crate::{
    crc::crc32,
    lzma::{self, Effort, Payload},
};
use format::{Folder, Frame, Method};

pub struct Outcome {
    pub bytes: Vec<u8>,
    pub folders: usize,
    pub smaller: usize,
}

struct Packed<'a> {
    folder: Folder,
    bytes: Cow<'a, [u8]>,
}

pub fn recompress(source: &[u8], effort: Effort) -> io::Result<Option<Outcome>> {
    let frame = Frame::read(source)?;
    let (header, mut data) = frame.header()?;
    let (folders, files) = format::main_header(&header, data.len())?;
    let count = folders.len();
    let streams: Vec<_> = folders
        .iter()
        .flat_map(|folder| folder.streams.iter().copied())
        .collect();
    let mut budget = effort.decoded_limit();
    let mut packed = Vec::with_capacity(count);
    for folder in folders {
        budget = budget
            .checked_sub(folder.unpacked)
            .ok_or_else(|| invalid("decoded 7z data exceeds the preset limit"))?;
        let (bytes, remaining) = data
            .split_at_checked(folder.packed)
            .ok_or_else(|| invalid("truncated 7z packed stream"))?;
        packed.push(Packed {
            folder,
            bytes: Cow::Borrowed(bytes),
        });
        data = remaining;
    }

    let can_join = effort == Effort::Archive
        && count > 1
        && packed
            .iter()
            .all(|item| item.folder.method.dictionary() <= 16 << 20);
    let (folder_output, smaller) = if can_join {
        let Some(joined) = join(&packed, effort)? else {
            return Ok(None);
        };
        (vec![joined], 1)
    } else {
        if !packed.iter().any(|item| eligible(&item.folder, effort)) {
            return Ok(None);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let smaller = if packed.len() > 1 {
            use rayon::prelude::*;
            let flags: Vec<bool> = packed
                .par_iter_mut()
                .map(|item| process_folder(item, effort))
                .collect::<io::Result<Vec<_>>>()?;
            flags.into_iter().filter(|&shrank| shrank).count()
        } else {
            usize::from(process_folder(&mut packed[0], effort)?)
        };
        #[cfg(target_arch = "wasm32")]
        let smaller = {
            let mut smaller = 0;
            for item in &mut packed {
                if process_folder(item, effort)? {
                    smaller += 1;
                }
            }
            smaller
        };
        if smaller == 0 {
            return Ok(None);
        }
        (packed, smaller)
    };

    let mut rebuilt = vec![0; 32];
    let mut folders = Vec::with_capacity(folder_output.len());
    for item in folder_output {
        rebuilt.extend_from_slice(&item.bytes);
        folders.push(item.folder);
    }
    let mut next = vec![1, 4]; // Plain header and main data stream descriptors.
    format::write_streams(&mut next, 0, &folders);
    next.extend_from_slice(files);
    let mut next = encoded_header(&next, rebuilt.len() - 32, &mut rebuilt)?.unwrap_or(next);
    let new_size = rebuilt.len() + next.len();
    if new_size + 256.max(source.len().div_ceil(100)) > source.len() {
        return Ok(None);
    }
    format::write_frame(&mut rebuilt, frame.version, &next);
    rebuilt.append(&mut next);

    let candidate = Frame::read(&rebuilt)?;
    let (candidate_header, candidate_data) = candidate.header()?;
    let (reparsed, candidate_files) = format::main_header(&candidate_header, candidate_data.len())?;
    let reparsed_streams = reparsed
        .iter()
        .flat_map(|folder| folder.streams.iter().copied());
    if candidate_files != files || reparsed_streams.ne(streams) {
        return Err(invalid("rewritten 7z file table failed verification"));
    }
    Ok(Some(Outcome {
        bytes: rebuilt,
        folders: count,
        smaller,
    }))
}

fn process_folder(item: &mut Packed<'_>, effort: Effort) -> io::Result<bool> {
    let try_recode = eligible(&item.folder, effort);
    let payload = item.folder.decode(&item.bytes, try_recode)?;
    if !try_recode {
        return Ok(false);
    }
    let (payload, dictionary) = prepare_payload(payload, item.folder.method, effort)?;
    if let Some((bytes, dictionary)) =
        lzma::recode(&payload, item.folder.packed, dictionary, effort)?
    {
        item.folder.method = Method::Lzma2(lzma::dictionary_property(dictionary));
        item.folder.packed = bytes.len();
        item.folder.packed_crc = item.folder.packed_crc.map(|_| crc32(&bytes));
        item.bytes = Cow::Owned(bytes);
        return Ok(true);
    }
    Ok(false)
}

fn eligible(folder: &Folder, effort: Effort) -> bool {
    let limit = match effort {
        Effort::Fast => 1 << 20,
        Effort::Smart => 4 << 20,
        Effort::Archive => 8 << 20,
    };
    folder.unpacked >= 8 << 10
        && folder.method.dictionary() <= limit
        && folder.method.dictionary() < folder.unpacked
        && (matches!(folder.method, Method::Copy) || folder.packed < folder.unpacked * 97 / 100)
}

fn prepare_payload(
    payload: Payload,
    method: Method,
    effort: Effort,
) -> io::Result<(Payload, usize)> {
    if !matches!(method, Method::Copy) {
        return Ok((payload, method.dictionary()));
    }
    let max = match effort {
        Effort::Fast => 1 << 20,
        Effort::Smart => 4 << 20,
        Effort::Archive => 8 << 20,
    };
    let dictionary =
        lzma::dictionary_size(lzma::dictionary_property(payload.bytes.len().min(max))).unwrap();
    Ok((
        lzma::payload_from_bytes(payload.bytes, dictionary, effort)?,
        dictionary,
    ))
}

fn join(packed: &[Packed<'_>], effort: Effort) -> io::Result<Option<Packed<'static>>> {
    let unpacked = packed.iter().map(|item| item.folder.unpacked).sum();
    let original_size = packed.iter().map(|item| item.folder.packed).sum();
    let mut dictionary = 4096;
    let mut combined = Payload {
        bytes: Vec::with_capacity(unpacked),
        tokens: Vec::new(),
        first_properties: None,
    };
    let mut streams = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let decoded: Vec<(Payload, usize)> = {
        use rayon::prelude::*;
        packed
            .par_iter()
            .map(|item| {
                let payload = item.folder.decode(&item.bytes, true)?;
                prepare_payload(payload, item.folder.method, effort)
            })
            .collect::<io::Result<Vec<_>>>()?
    };
    #[cfg(target_arch = "wasm32")]
    let decoded: Vec<(Payload, usize)> = packed
        .iter()
        .map(|item| {
            let payload = item.folder.decode(&item.bytes, true)?;
            prepare_payload(payload, item.folder.method, effort)
        })
        .collect::<io::Result<Vec<_>>>()?;

    for (item, (payload, window)) in packed.iter().zip(decoded) {
        dictionary = dictionary.max(window);
        if payload.tokens.len() > lzma::MAX_TOKENS - combined.tokens.len() {
            return Err(invalid("combined 7z folders exceed the token budget"));
        }
        combined.bytes.extend_from_slice(&payload.bytes);
        combined.tokens.extend(payload.tokens);
        combined.first_properties = combined.first_properties.or(payload.first_properties);
        streams.extend_from_slice(&item.folder.streams);
    }
    let Some((bytes, dictionary)) = lzma::recode(&combined, original_size, dictionary, effort)?
    else {
        return Ok(None);
    };
    let folder = Folder {
        method: Method::Lzma2(lzma::dictionary_property(dictionary)),
        packed: bytes.len(),
        unpacked,
        packed_crc: packed
            .iter()
            .any(|item| item.folder.packed_crc.is_some())
            .then(|| crc32(&bytes)),
        unpacked_crc: Some(crc32(&combined.bytes)),
        streams,
    };
    Ok(Some(Packed {
        folder,
        bytes: Cow::Owned(bytes),
    }))
}

fn encoded_header(
    plain: &[u8],
    position: usize,
    output: &mut Vec<u8>,
) -> io::Result<Option<Vec<u8>>> {
    if plain.len() < 128 {
        return Ok(None);
    }
    let property = lzma::dictionary_property(plain.len().min(1 << 20));
    let encoded = lzma::encode_header(plain, lzma::dictionary_size(property).unwrap())?;
    let crc = crc32(plain);
    let folder = Folder {
        method: Method::Lzma2(property),
        packed: encoded.len(),
        unpacked: plain.len(),
        packed_crc: None,
        unpacked_crc: Some(crc),
        streams: vec![format::Substream {
            size: plain.len(),
            crc: Some(crc),
        }],
    };
    let mut next = vec![0x17];
    format::write_streams(&mut next, position, &[folder]);
    if encoded.len() + next.len() >= plain.len() {
        return Ok(None);
    }
    output.extend_from_slice(&encoded);
    Ok(Some(next))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_multifolder_7z(files_data: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![0u8; 32];
        let mut folders = Vec::with_capacity(files_data.len());
        for data in files_data {
            let crc = crc32(data);
            out.extend_from_slice(data);
            folders.push(Folder {
                method: Method::Copy,
                packed: data.len(),
                unpacked: data.len(),
                packed_crc: None,
                unpacked_crc: Some(crc),
                streams: vec![format::Substream {
                    size: data.len(),
                    crc: Some(crc),
                }],
            });
        }
        let mut header = vec![1, 4]; // HEADER, MAIN_STREAMS
        format::write_streams(&mut header, 0, &folders);
        // FILES header with UTF-16LE names "f0\0f1\0..."
        header.push(5); // FILES
        header.push(files_data.len() as u8);
        let mut names = vec![0u8]; // external = 0
        for i in 0..files_data.len() {
            for ch in format!("f{i}.txt").encode_utf16() {
                names.extend_from_slice(&ch.to_le_bytes());
            }
            names.extend_from_slice(&[0, 0]);
        }
        header.push(0x11); // kName
        header.push(names.len() as u8);
        header.extend_from_slice(&names);
        header.push(0); // END files
        header.push(0); // END header

        format::write_frame(&mut out, [0, 4], &header);
        out.extend_from_slice(&header);
        out
    }

    fn decode_all_7z(source: &[u8]) -> Vec<u8> {
        let frame = Frame::read(source).unwrap();
        let (header, mut data) = frame.header().unwrap();
        let (folders, _) = format::main_header(&header, data.len()).unwrap();
        let mut out = Vec::new();
        for folder in folders {
            let (packed, rem) = data.split_at(folder.packed);
            data = rem;
            let payload = folder.decode(packed, false).unwrap();
            out.extend_from_slice(&payload.bytes);
        }
        out
    }

    #[test]
    fn multifolder_7z_recompress_roundtrip() {
        let files_data: Vec<Vec<u8>> = (0..4usize)
            .map(|f| {
                let mut v = Vec::with_capacity(24 << 10);
                for i in 0..600u32 {
                    v.extend_from_slice(
                        format!("folder-{f}-line-{i:04}: repeated_7z_content_{:02}\n", i % 41)
                            .as_bytes(),
                    );
                }
                v
            })
            .collect();
        let expected: Vec<u8> = files_data.iter().flatten().copied().collect();
        let archive = build_multifolder_7z(&files_data);
        assert_eq!(decode_all_7z(&archive), expected);

        for effort in [Effort::Fast, Effort::Smart, Effort::Archive] {
            let outcome = recompress(&archive, effort).unwrap().unwrap();
            assert!(outcome.bytes.len() < archive.len());
            assert_eq!(decode_all_7z(&outcome.bytes), expected);
        }
    }
}
