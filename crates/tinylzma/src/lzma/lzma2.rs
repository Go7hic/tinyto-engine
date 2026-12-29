use std::io;

use super::{
    invalid,
    model::{Model, Properties, Token},
    range, take, take_byte,
};

const MAX_RAW_CHUNK: usize = 1 << 16;
const MAX_DECODED_CHUNK: usize = 1 << 21;
pub const MAX_TOKENS: usize = 4 << 20;

pub struct Payload {
    pub bytes: Vec<u8>,
    pub tokens: Vec<Token>,
    pub first_properties: Option<Properties>,
}

pub fn decode(
    mut input: &[u8],
    expected_size: usize,
    dictionary: usize,
    collect_tokens: bool,
) -> io::Result<Payload> {
    let mut bytes = Vec::with_capacity(expected_size.min(1 << 20));
    let mut tokens = Vec::new();
    let mut model = None;
    let mut properties = None;
    let mut first_properties = None;
    let mut dictionary_start = 0;
    let mut dictionary_initialized = false;

    loop {
        let control = take_byte(&mut input)?;
        if control == 0 {
            if !input.is_empty() || bytes.len() != expected_size {
                return Err(invalid(
                    "LZMA2 end marker or decoded size does not match the block",
                ));
            }
            return Ok(Payload {
                bytes,
                tokens,
                first_properties,
            });
        }
        if control == 1 || control >= 0xe0 {
            dictionary_initialized = true;
            dictionary_start = bytes.len();
            properties = None;
            model = None;
        }
        if !dictionary_initialized {
            return Err(invalid("LZMA2 chunk requires a dictionary reset"));
        }
        let size_low = take_size(&mut input)?;
        if control <= 2 {
            check_size(expected_size, bytes.len(), size_low)?;
            // Control 2 appends history while retaining the previous model.
            bytes.extend_from_slice(take(&mut input, size_low)?);
            if collect_tokens {
                push_token(&mut tokens, Token::Raw(size_low as u32))?;
            }
            continue;
        }
        if control < 0x80 {
            return Err(invalid("invalid LZMA2 chunk control byte"));
        }
        let size = (usize::from(control & 31) << 16) + size_low;
        check_size(expected_size, bytes.len(), size)?;
        let compressed_size = take_size(&mut input)?;
        if control >= 0xc0 {
            let properties_byte = take_byte(&mut input)?;
            let decoded = Properties::read(properties_byte)?;
            properties = Some(decoded);
            first_properties.get_or_insert(decoded);
        }
        if control >= 0xa0 {
            let properties =
                properties.ok_or_else(|| invalid("LZMA2 properties were not initialized"))?;
            model = Some(Model::new(properties));
        }
        let model = model
            .as_mut()
            .ok_or_else(|| invalid("LZMA2 chunk requires a state reset"))?;
        let mut decoder = range::Decoder::new(take(&mut input, compressed_size)?)?;
        unpack_tokens(
            &mut decoder,
            model,
            &mut bytes,
            size,
            dictionary_start,
            dictionary,
            collect_tokens.then_some(&mut tokens),
        )?;
        decoder.finish()?;
    }
}

pub fn decode_lzma1(
    input: &[u8],
    expected_size: usize,
    properties: &[u8; 5],
    collect_tokens: bool,
) -> io::Result<Payload> {
    let properties_byte = Properties::read(properties[0])?;
    let dictionary = u32::from_le_bytes(properties[1..].try_into().unwrap()).max(4096) as usize;
    let mut model = Model::new(properties_byte);
    let mut decoder = range::Decoder::new(input)?;
    let mut bytes = Vec::with_capacity(expected_size.min(1 << 20));
    let mut tokens = Vec::new();
    unpack_tokens(
        &mut decoder,
        &mut model,
        &mut bytes,
        expected_size,
        0,
        dictionary,
        collect_tokens.then_some(&mut tokens),
    )?;
    if decoder.finish().is_err() {
        let marker = model.decode(&mut decoder, &bytes)?;
        if decoder.is_truncated()
            || !matches!(
                marker,
                Token::Copy {
                    distance: u32::MAX,
                    length: 2
                }
            )
        {
            return Err(invalid("invalid LZMA1 end marker"));
        }
        decoder.finish()?;
    }
    Ok(Payload {
        bytes,
        tokens,
        first_properties: Some(properties_byte),
    })
}

fn unpack_tokens(
    decoder: &mut range::Decoder<'_>,
    model: &mut Model,
    bytes: &mut Vec<u8>,
    size: usize,
    dictionary_start: usize,
    dictionary: usize,
    mut tokens: Option<&mut Vec<Token>>,
) -> io::Result<()> {
    let end = bytes.len() + size;
    while bytes.len() < end {
        let token = model.decode(decoder, &bytes[dictionary_start..])?;
        if decoder.is_truncated() {
            return Err(invalid("truncated LZMA range data"));
        }
        match token {
            Token::Literal(value) => bytes.push(value),
            Token::Copy { length, distance } => {
                let length = usize::from(length);
                let distance = distance as usize;
                if length > end - bytes.len()
                    || distance >= dictionary
                    || distance >= bytes.len() - dictionary_start
                {
                    return Err(invalid("LZMA match exceeds chunk or dictionary bounds"));
                }
                let start = bytes.len() - distance - 1;
                if distance == 0 {
                    bytes.resize(bytes.len() + length, bytes[start]);
                } else if distance + 1 >= length {
                    bytes.extend_from_within(start..start + length);
                } else if length >= 32 {
                    let begin = bytes.len();
                    bytes.extend_from_within(start..begin);
                    while bytes.len() - begin < length {
                        let copied = bytes.len() - begin;
                        bytes.extend_from_within(begin..begin + copied.min(length - copied));
                    }
                } else {
                    for offset in 0..length {
                        bytes.push(bytes[start + offset]);
                    }
                }
            }
            Token::Raw(_) => unreachable!(),
        }
        if let Some(ref mut tokens) = tokens {
            push_token(tokens, token)?;
        }
    }
    Ok(())
}

fn push_token(tokens: &mut Vec<Token>, token: Token) -> io::Result<()> {
    if tokens.len() == MAX_TOKENS {
        return Err(invalid("LZMA payload exceeds the token budget"));
    }
    tokens.push(token);
    Ok(())
}

fn check_size(limit: usize, decoded: usize, chunk_size: usize) -> io::Result<()> {
    if chunk_size > limit - decoded {
        return Err(invalid("LZMA2 chunk exceeds the indexed decoded size"));
    }
    Ok(())
}

fn take_size(input: &mut &[u8]) -> io::Result<usize> {
    let size: [u8; 2] = take(input, 2)?.try_into().unwrap();
    Ok(usize::from(u16::from_be_bytes(size)) + 1)
}

// Replay a parse with fresh probability contexts and independently sized chunks.
pub(super) fn encode(
    bytes: &[u8],
    tokens: &[Token],
    properties: Properties,
    reprice: bool,
) -> io::Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut position = 0;
    let mut tokens = tokens.iter().copied().peekable();
    let mut model = None;
    while let Some(token) = tokens.peek().copied() {
        let initial = position == 0;
        if let Token::Raw(length) = token {
            let length = length as usize;
            debug_assert!((1..=MAX_RAW_CHUNK).contains(&length));
            output.push(if initial { 1 } else { 2 });
            put_size(&mut output, length);
            output.extend_from_slice(&bytes[position..position + length]);
            position += length;
            tokens.next();
            model = None;
            continue;
        }

        let new_model = model.is_none();
        let model = model.get_or_insert_with(|| Model::new(properties));
        let mut encoder = range::Encoder::with_capacity(
            (bytes.len() - position).min(MAX_RAW_CHUNK).max(256),
        );
        let start = position;
        while let Some(next) = tokens.peek().copied() {
            if matches!(next, Token::Raw(_))
                || position - start + next.len() > MAX_DECODED_CHUNK
                || encoder.buffered_bytes() >= 65_000
            {
                break;
            }
            if reprice && model.prefer_literals(bytes, position, next) {
                for end in position..position + next.len() {
                    model.encode(&mut encoder, &bytes[..end], Token::Literal(bytes[end]));
                }
                position += next.len();
                tokens.next();
                continue;
            }
            let command = match next {
                // A different context reset can change the recent-distance stack.
                Token::Copy {
                    distance,
                    length: 1,
                } if distance != model.repeats[0] => Token::Literal(bytes[position]),
                _ => next,
            };
            model.encode(&mut encoder, &bytes[..position], command);
            position += next.len();
            tokens.next();
        }
        let compressed = encoder.finish();
        if compressed.len() > MAX_RAW_CHUNK || position == start {
            return Err(invalid("encoded LZMA2 chunk exceeded its size limit"));
        }
        let size = position - start - 1;
        let control = if initial {
            0xe0
        } else if new_model {
            0xc0
        } else {
            0x80
        };
        output.push(control | (size >> 16) as u8);
        put_size(&mut output, (size & 65_535) + 1);
        put_size(&mut output, compressed.len());
        if new_model {
            output.push(properties.encode());
        }
        output.extend_from_slice(&compressed);
    }
    output.push(0);
    Ok(output)
}

fn put_size(output: &mut Vec<u8>, size: usize) {
    output.extend_from_slice(&((size - 1) as u16).to_be_bytes());
}
