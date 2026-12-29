use super::Error;

const CLEAR: usize = 256;
const END: usize = 257;
const FIRST: usize = 258;
const CAPACITY: usize = 1 << 12;
const INVALID: Error = Error::Invalid("LZW strip");

pub(super) fn decode(mut input: &[u8], size: usize) -> Result<Vec<u8>, Error> {
    // A dictionary word already occurs in the decoded strip. Remember that range.
    let mut dictionary = [(0u32, 0u16); CAPACITY];
    let mut width = 9;
    let mut next = FIRST;
    let mut previous = None;
    let mut output = Vec::with_capacity(size);
    let mut pending = 0u32;
    let mut bits = 0;
    let mut started = false;

    loop {
        while bits < width {
            let (&byte, tail) = input.split_first().ok_or(INVALID)?;
            input = tail;
            pending = (pending << 8) | u32::from(byte);
            bits += 8;
        }
        bits -= width;
        let code = ((pending >> bits) & ((1 << width) - 1)) as usize;
        match code {
            CLEAR => {
                started = true;
                width = 9;
                next = FIRST;
                previous = None;
                continue;
            }
            _ if !started => return Err(INVALID),
            END if input.is_empty() && output.len() == size => return Ok(output),
            END => return Err(INVALID),
            _ => {}
        }
        let repeated = code == next;
        let at = output.len();
        let length = if code < CLEAR {
            if at == size {
                return Err(INVALID);
            }
            let sample = code as u8;
            output.push(sample);
            1
        } else {
            let (start, len) = if repeated {
                previous.ok_or(INVALID)?
            } else if code < next {
                let (start, len) = dictionary[code];
                (start as usize, usize::from(len))
            } else {
                return Err(INVALID);
            };
            let length = len + usize::from(repeated);
            if length > size - at {
                return Err(INVALID);
            }
            let first = output[start];
            output.extend_from_within(start..start + len);
            if repeated {
                output.push(first);
            }
            length
        };
        // The previous word and this word's first byte are now contiguous.
        if let Some((start, len)) = previous.filter(|_| next < CAPACITY) {
            dictionary[next] = (start as u32, (len + 1) as u16);
            next += 1;
            if width < 12 && next == (1 << width) - 1 {
                // TIFF raises the code width one dictionary entry earlier than GIF.
                width += 1;
            }
        }
        previous = Some((at, length));
    }
}

pub(super) fn encode(input: &[u8]) -> Vec<u8> {
    if input.len() >= 64 * 1024 {
        encode_with_table::<16384>(input)
    } else {
        encode_with_table::<8192>(input)
    }
}

fn encode_with_table<const SLOTS: usize>(input: &[u8]) -> Vec<u8> {
    // Generation-stamped hash table: upper 32 bits hold the generation tag,
    // bits 12..32 hold the 20-bit (prefix, suffix) key, bits 0..12 hold the 12-bit code.
    let mut dictionary = vec![0u64; SLOTS];
    let mut generation = 1u32;
    let hash_shift = u32::BITS - SLOTS.ilog2();
    let mask = SLOTS - 1;
    let mut output = Vec::with_capacity(input.len() / 2 + 64);
    let (mut pending, mut bits) = (0u64, 0u32);
    let mut emit = |code: usize, width: u32| {
        pending = (pending << width) | (code as u64);
        bits += width;
        if bits >= 32 {
            bits -= 32;
            output.extend_from_slice(&((pending >> bits) as u32).to_be_bytes());
        }
    };

    let (mut next, mut width) = (FIRST, 9);
    emit(CLEAR, width);
    if let Some((&first, rest)) = input.split_first() {
        let mut prefix = usize::from(first);
        let mut gen_bits = u64::from(generation) << 32;
        for &suffix in rest {
            let key = ((prefix as u32) << 8) | u32::from(suffix);
            let target = gen_bits | (u64::from(key) << 12);
            let mut slot = (key.wrapping_mul(0x9e37_79b9) >> hash_shift) as usize;
            let mut found = false;
            loop {
                let entry = dictionary[slot];
                if (entry >> 32) as u32 != generation {
                    break;
                }
                if (entry & !0xfff) == target {
                    prefix = (entry & 0xfff) as usize;
                    found = true;
                    break;
                }
                slot = (slot + 1) & mask;
            }
            if found {
                continue;
            }
            emit(prefix, width);
            if next == CAPACITY {
                emit(CLEAR, width);
                (next, width) = (FIRST, 9);
                generation = generation.wrapping_add(1);
                if generation == 0 {
                    dictionary.fill(0);
                    generation = 1;
                }
                gen_bits = u64::from(generation) << 32;
            } else {
                if width < 12 && next == (1 << width) - 1 {
                    width += 1;
                }
                dictionary[slot] = target | (next as u64);
                next += 1;
            }
            prefix = usize::from(suffix);
        }
        emit(prefix, width);
        if width < 12 && next == (1 << width) - 1 {
            width += 1;
        }
    }
    emit(END, width);
    while bits >= 8 {
        bits -= 8;
        output.push((pending >> bits) as u8);
    }
    if bits > 0 {
        output.push((pending << (8 - bits)) as u8);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::{decode, encode, encode_with_table, INVALID};

    #[test]
    fn reads_repeated_words_at_the_next_dictionary_code() {
        let samples = b"x".repeat(100_000);
        let encoded = encode(&samples);
        assert_eq!(decode(&encoded, samples.len()).unwrap(), samples);
        assert_eq!(decode(&encoded, samples.len() - 1), Err(INVALID));
    }

    #[test]
    fn handles_width_changes_and_dictionary_resets() {
        let mut state = 19u32;
        let bytes: Vec<_> = (0..80_000)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect();
        assert_eq!(encode_with_table::<8192>(&bytes), encode_with_table::<16384>(&bytes));
        for len in [0, 1, 253, 254, 255, 256, 257, 767, 768, 769, 65_535, 65_536, 80_000] {
            let input = &bytes[..len];
            assert_eq!(decode(&encode(input), len).unwrap(), input);
        }
    }
}
