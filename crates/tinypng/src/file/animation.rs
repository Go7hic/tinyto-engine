//! Exact APNG frame repacking with the static PNG codec's scanline routines.

use super::{
    blocks_critical_edit, build_adaptive_scanlines, inflate, read_chunks, unfilter, Chunk, Header,
    Pass, PngError, ReadLimits, SIGNATURE,
};
use crate::{deflate, filter, write_chunk, IDAT_CHUNK_SIZE};

/// Outcome of inspecting and attempting to recompress an animated PNG (APNG).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApngOutcome {
    /// Input is not an animated PNG (contains no `acTL` chunk).
    NotAnimated,
    /// Input is a valid APNG, but could not be made strictly smaller (or contains
    /// critical chunks that block safe frame rewriting).
    Unchanged,
    /// Input is a valid APNG and was strictly reduced.
    Optimized(Vec<u8>),
}

enum ParsedFrames {
    NotAnimated,
    Uneditable,
    Frames(Vec<Frame>),
}

/// Recompresses the default image and the animation's frame rectangles.
/// Preserves sample depth, chunk metadata and frame controls.
pub fn recompress_apng(input: &[u8], limits: ReadLimits) -> Result<Option<Vec<u8>>, PngError> {
    match recompress_apng_outcome(input, limits)? {
        ApngOutcome::Optimized(out) => Ok(Some(out)),
        ApngOutcome::NotAnimated | ApngOutcome::Unchanged => Ok(None),
    }
}

/// Recompresses an APNG while distinguishing non-animated PNGs from already-optimal APNGs.
pub fn recompress_apng_outcome(
    input: &[u8],
    limits: ReadLimits,
) -> Result<ApngOutcome, PngError> {
    let chunks = read_chunks(input)?;
    let canvas = Header::parse(chunks[0].data)?;
    let frames = match read_frames(&chunks, canvas)? {
        ParsedFrames::NotAnimated => return Ok(ApngOutcome::NotAnimated),
        ParsedFrames::Uneditable => return Ok(ApngOutcome::Unchanged),
        ParsedFrames::Frames(frames) => frames,
    };
    let mut edits: Vec<_> = (0..chunks.len()).map(|_| Edit::Keep).collect();
    let mut budget = limits.max_decoded_bytes;
    let mut work = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let header = frame.header;
        let pixels = (header.width as usize)
            .checked_mul(header.height as usize)
            .ok_or(PngError::ResourceLimit)?;
        let passes = header.passes()?;
        let decoded_bytes = passes.last().expect("nonempty frame").end;
        if pixels > limits.max_pixels || decoded_bytes > budget {
            continue;
        }
        budget -= decoded_bytes;
        work.push((index, passes, decoded_bytes));
    }

    #[cfg(feature = "parallel")]
    let results: Vec<(usize, Option<Vec<u8>>)> = {
        use rayon::prelude::*;
        let workers = rayon::current_num_threads().max(1);
        let max_frame_bytes = work.iter().map(|&(_, _, b)| b).max().unwrap_or(0);
        // Bound concurrent decoded-frame working sets (~32 MiB across active workers) while
        // keeping full multi-core throughput for normal APNGs.
        let max_concurrent_frames = if max_frame_bytes == 0 {
            workers
        } else {
            ((32 * 1024 * 1024) / max_frame_bytes.saturating_mul(3).max(1)).clamp(1, workers)
        };
        let parallelize_trials = work.len() < workers && max_frame_bytes <= 8 * 1024 * 1024;
        if max_concurrent_frames >= work.len() || max_concurrent_frames >= workers {
            work.into_par_iter()
                .map(|(index, passes, decoded_bytes)| {
                    frames[index]
                        .recompress_validated(&chunks, &passes, decoded_bytes, parallelize_trials)
                        .map(|bits| (index, bits))
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            let mut out = Vec::with_capacity(work.len());
            for chunk in work.chunks(max_concurrent_frames) {
                let batch = chunk
                    .par_iter()
                    .map(|(index, passes, decoded_bytes)| {
                        frames[*index]
                            .recompress_validated(&chunks, passes, *decoded_bytes, false)
                            .map(|bits| (*index, bits))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                out.extend(batch);
            }
            out
        }
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<(usize, Option<Vec<u8>>)> = work
        .into_iter()
        .map(|(index, passes, decoded_bytes)| {
            frames[index]
                .recompress_validated(&chunks, &passes, decoded_bytes, false)
                .map(|bits| (index, bits))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut changed = false;
    for (index, bits) in results {
        let Some(bits) = bits else {
            continue;
        };
        let (&first, rest) = frames[index].data.split_first().expect("validated frame data");
        edits[first] = Edit::Replace(bits);
        for &chunk_idx in rest {
            edits[chunk_idx] = Edit::Remove;
        }
        changed = true;
    }
    if !changed {
        return Ok(ApngOutcome::Unchanged);
    }

    let mut output = Vec::with_capacity(input.len());
    output.extend_from_slice(SIGNATURE);
    let mut sequence = 0;
    for (chunk, edit) in chunks.iter().zip(edits) {
        match edit {
            Edit::Keep => {
                if matches!(&chunk.kind, b"fcTL" | b"fdAT") {
                    if read_integer(chunk.data, 0)? == sequence {
                        output.extend_from_slice(chunk.encoded);
                        sequence += 1;
                    } else {
                        write_numbered(&mut output, &chunk.kind, &chunk.data[4..], &mut sequence);
                    }
                } else {
                    output.extend_from_slice(chunk.encoded);
                }
            }
            Edit::Remove => {}
            Edit::Replace(bits) => {
                for part in bits.chunks(IDAT_CHUNK_SIZE) {
                    if &chunk.kind == b"IDAT" {
                        write_chunk(&mut output, b"IDAT", part);
                    } else {
                        write_numbered(&mut output, b"fdAT", part, &mut sequence);
                    }
                }
            }
        }
    }
    if output.len() < input.len() {
        Ok(ApngOutcome::Optimized(output))
    } else {
        Ok(ApngOutcome::Unchanged)
    }
}

enum Edit {
    Keep,
    Remove,
    Replace(Vec<u8>),
}

struct Frame {
    header: Header,
    data: Vec<usize>,
}

fn read_frames(chunks: &[Chunk<'_>], canvas: Header) -> Result<ParsedFrames, PngError> {
    let mut frames = vec![Frame {
        header: canvas,
        data: Vec::new(),
    }];
    let mut expected_frames = None;
    let mut controls = 0;
    let mut next_sequence = 0u32;
    let mut idat_finished = false;
    let mut palette_present = false;
    for (index, chunk) in chunks.iter().enumerate().skip(1) {
        let started_idat = !frames[0].data.is_empty();
        idat_finished |= started_idat && &chunk.kind != b"IDAT";
        match &chunk.kind {
            b"acTL" if expected_frames.is_none() && !started_idat && chunk.data.len() == 8 => {
                let count = read_integer(chunk.data, 0)?;
                if count == 0 || count as usize > chunks.len() {
                    return Err(PngError::Invalid("APNG frame count"));
                }
                expected_frames = Some(count);
            }
            b"fcTL" if expected_frames.is_some() && chunk.data.len() == 26 => {
                check_sequence(chunk.data, &mut next_sequence)?;
                let header = read_frame_header(chunk.data, canvas)?;
                if !started_idat {
                    if controls != 0
                        || (header.width, header.height) != (canvas.width, canvas.height)
                    {
                        return Err(PngError::Invalid("APNG default frame geometry"));
                    }
                } else {
                    if frames.last().is_some_and(|frame| frame.data.is_empty()) {
                        return Err(PngError::Invalid("APNG empty frame"));
                    }
                    frames.push(Frame {
                        header,
                        data: Vec::new(),
                    });
                }
                controls += 1;
            }
            b"IDAT" if !idat_finished && (canvas.color != 3 || palette_present) => {
                if expected_frames.is_none() {
                    return Ok(ParsedFrames::NotAnimated);
                }
                frames[0].data.push(index);
            }
            b"fdAT" if frames.len() > 1 && chunk.data.len() >= 4 => {
                check_sequence(chunk.data, &mut next_sequence)?;
                frames.last_mut().expect("animation frame").data.push(index);
            }
            b"PLTE" if !palette_present && !started_idat => {
                let count = chunk.data.len() / 3;
                if count == 0
                    || count > 256
                    || chunk.data.len() % 3 != 0
                    || matches!(canvas.color, 0 | 4)
                    || (canvas.color == 3 && count > 1 << canvas.depth)
                {
                    return Err(PngError::Invalid("PLTE fields"));
                }
                palette_present = true;
            }
            b"IEND" => {}
            b"IHDR" | b"IDAT" | b"PLTE" | b"fcTL" | b"fdAT" | b"acTL" => {
                return Err(PngError::Invalid("APNG chunk order or size"));
            }
            kind if kind[0].is_ascii_uppercase() || blocks_critical_edit(kind) => {
                return Ok(if expected_frames.is_some() {
                    ParsedFrames::Uneditable
                } else {
                    ParsedFrames::NotAnimated
                });
            }
            _ => {}
        }
    }
    if expected_frames != Some(controls) || frames.iter().any(|frame| frame.data.is_empty()) {
        return Err(PngError::Invalid("APNG missing frame data"));
    }
    Ok(ParsedFrames::Frames(frames))
}

fn read_frame_header(data: &[u8], canvas: Header) -> Result<Header, PngError> {
    let width = read_integer(data, 4)?;
    let height = read_integer(data, 8)?;
    let x = read_integer(data, 12)?;
    let y = read_integer(data, 16)?;
    if width == 0
        || height == 0
        || width.checked_add(x).is_none_or(|end| end > canvas.width)
        || height.checked_add(y).is_none_or(|end| end > canvas.height)
        || data[24] > 2
        || data[25] > 1
    {
        return Err(PngError::Invalid("APNG frame controls"));
    }
    Ok(Header {
        width,
        height,
        ..canvas
    })
}

fn read_integer(data: &[u8], offset: usize) -> Result<u32, PngError> {
    let bytes = data
        .get(offset..offset + 4)
        .ok_or(PngError::Invalid("missing APNG integer"))?;
    Ok(u32::from_be_bytes(bytes.try_into().unwrap()))
}

fn check_sequence(data: &[u8], next: &mut u32) -> Result<(), PngError> {
    if read_integer(data, 0)? != *next {
        return Err(PngError::Invalid("APNG sequence number"));
    }
    *next = next.checked_add(1).ok_or(PngError::ResourceLimit)?;
    Ok(())
}

fn write_numbered(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8], sequence: &mut u32) {
    let mut payload = Vec::with_capacity(4 + data.len());
    payload.extend_from_slice(&sequence.to_be_bytes());
    payload.extend_from_slice(data);
    write_chunk(output, kind, &payload);
    *sequence += 1;
}

impl Frame {
    fn recompress_validated(
        &self,
        chunks: &[Chunk<'_>],
        passes: &[Pass],
        decoded_bytes: usize,
        parallelize_trials: bool,
    ) -> Result<Option<Vec<u8>>, PngError> {
        let header = self.header;
        let first = self.data[0];
        let frame_stream = &chunks[first].kind == b"fdAT";
        let overhead = if frame_stream { 16 } else { 12 };
        let old_size: usize = self
            .data
            .iter()
            .map(|&index| chunks[index].encoded.len())
            .sum();
        let compressed = self
            .data
            .iter()
            .flat_map(|&index| {
                chunks[index].data[if frame_stream { 4 } else { 0 }..]
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        let filtered = inflate::decompress(&compressed, decoded_bytes)
            .map_err(|_| PngError::Invalid("APNG zlib stream"))?;
        let mut original = filtered.clone();
        let stride = (header.channels() * usize::from(header.depth)).div_ceil(8);
        for pass in passes {
            unfilter(&mut original[pass.start..pass.end], pass.bytes, stride)?;
        }

        // Screen independent filter candidates with fast DEFLATE while keeping only the running
        // best candidate (exact tie-breaking on lowest trial index). Cheap-to-rebuild fixed filter
        // buffers are dropped immediately instead of retaining all 7-8 full-frame buffers in RAM.
        #[derive(Clone, Copy)]
        enum Trial {
            Original,
            Adaptive,
            Fixed(u8),
            EntropySubUp,
        }
        struct TrialOutcome {
            index: usize,
            trial: Trial,
            bytes: Vec<u8>,
            adaptive_filtered: Option<Vec<u8>>,
        }
        let mut trials = Vec::with_capacity(8);
        trials.push(Trial::Original);
        trials.push(Trial::Adaptive);
        for kind in 0..=4 {
            trials.push(Trial::Fixed(kind));
        }
        if header.depth == 16 {
            trials.push(Trial::EntropySubUp);
        }

        let eval_trial = |(index, trial): (usize, &Trial)| -> Option<TrialOutcome> {
            match *trial {
                Trial::Original => Some(TrialOutcome {
                    index,
                    trial: Trial::Original,
                    bytes: deflate::compress(&filtered),
                    adaptive_filtered: None,
                }),
                Trial::Adaptive => {
                    let (adaptive, _) =
                        build_adaptive_scanlines(header, passes, decoded_bytes, &original, false);
                    if adaptive == filtered {
                        return None;
                    }
                    let bytes = deflate::compress(&adaptive);
                    Some(TrialOutcome {
                        index,
                        trial: Trial::Adaptive,
                        bytes,
                        adaptive_filtered: Some(adaptive),
                    })
                }
                Trial::Fixed(kind) => {
                    let mut filtered_trial = vec![0; decoded_bytes];
                    for pass in passes {
                        let range = pass.start..pass.end;
                        filter::fixed_into(
                            &mut filtered_trial[range.clone()],
                            &original[range],
                            pass.bytes,
                            stride,
                            kind,
                        );
                    }
                    if kind != 0 && filtered_trial == filtered {
                        return None;
                    }
                    let bytes = deflate::compress(&filtered_trial);
                    drop(filtered_trial);
                    Some(TrialOutcome {
                        index,
                        trial: Trial::Fixed(kind),
                        bytes,
                        adaptive_filtered: None,
                    })
                }
                Trial::EntropySubUp => {
                    let mut filtered_trial = vec![0; decoded_bytes];
                    for pass in passes {
                        let range = pass.start..pass.end;
                        filter::entropy_sub_up_into(
                            &mut filtered_trial[range.clone()],
                            &original[range],
                            pass.bytes,
                            stride,
                        );
                    }
                    let bytes = deflate::compress(&filtered_trial);
                    drop(filtered_trial);
                    Some(TrialOutcome {
                        index,
                        trial: Trial::EntropySubUp,
                        bytes,
                        adaptive_filtered: None,
                    })
                }
            }
        };

        let pick_better = |a: Option<TrialOutcome>, b: Option<TrialOutcome>| match (a, b) {
            (Some(x), Some(y)) => {
                if (x.bytes.len(), x.index) <= (y.bytes.len(), y.index) {
                    Some(x)
                } else {
                    Some(y)
                }
            }
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        };

        #[cfg(feature = "parallel")]
        let winner = if parallelize_trials {
            use rayon::prelude::*;
            trials
                .par_iter()
                .enumerate()
                .map(eval_trial)
                .reduce(|| None, pick_better)
        } else {
            trials
                .iter()
                .enumerate()
                .fold(None, |acc, item| pick_better(acc, eval_trial(item)))
        };
        #[cfg(not(feature = "parallel"))]
        let winner = {
            let _ = parallelize_trials;
            trials
                .iter()
                .enumerate()
                .fold(None, |acc, item| pick_better(acc, eval_trial(item)))
        };

        let (mut best, winner_trial, winner_adaptive) = match winner {
            Some(outcome) => (outcome.bytes, Some(outcome.trial), outcome.adaptive_filtered),
            None => (Vec::new(), None, None),
        };
        let archive_estimate = if best.is_empty() {
            usize::MAX
        } else {
            best.len()
        };

        // Only spend slow archive DEFLATE when the frame is non-trivial and fast screening is
        // close enough to the existing frame size to yield meaningful savings.
        let archive_worthwhile = decoded_bytes >= 256
            && archive_estimate <= old_size.saturating_add(old_size / 8).saturating_add(64);
        if archive_worthwhile {
            if let Some(trial) = winner_trial {
                let candidate = match trial {
                    Trial::Original => deflate::archive_zlib(&filtered),
                    Trial::Adaptive => deflate::archive_zlib(
                        winner_adaptive.as_deref().unwrap_or(&filtered),
                    ),
                    Trial::Fixed(kind) => {
                        let mut buf = vec![0; decoded_bytes];
                        for pass in passes {
                            let range = pass.start..pass.end;
                            filter::fixed_into(
                                &mut buf[range.clone()],
                                &original[range],
                                pass.bytes,
                                stride,
                                kind,
                            );
                        }
                        deflate::archive_zlib(&buf)
                    }
                    Trial::EntropySubUp => {
                        let mut buf = vec![0; decoded_bytes];
                        for pass in passes {
                            let range = pass.start..pass.end;
                            filter::entropy_sub_up_into(
                                &mut buf[range.clone()],
                                &original[range],
                                pass.bytes,
                                stride,
                            );
                        }
                        deflate::archive_zlib(&buf)
                    }
                };
                if candidate.len() < best.len() {
                    best = candidate;
                }
            }
        }
        drop(winner_adaptive);
        drop(filtered);
        if best.len() > compressed.len() {
            best = compressed;
        }
        if best.len() + best.len().div_ceil(IDAT_CHUNK_SIZE) * overhead >= old_size {
            return Ok(None);
        }
        let mut check = inflate::decompress(&best, decoded_bytes)
            .map_err(|_| PngError::Invalid("APNG candidate zlib stream"))?;
        for pass in passes {
            unfilter(&mut check[pass.start..pass.end], pass.bytes, stride)?;
            let before = original[pass.start..pass.end].chunks_exact(pass.bytes + 1);
            let after = check[pass.start..pass.end].chunks_exact(pass.bytes + 1);
            if !before.zip(after).all(|(a, b)| a[1..] == b[1..]) {
                return Err(PngError::Invalid("APNG candidate changed frame samples"));
            }
        }
        Ok(Some(best))
    }
}
