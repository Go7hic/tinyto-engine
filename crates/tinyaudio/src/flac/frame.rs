use super::bits::{crc16, crc8, Reader};
use super::{invalid, io};

pub const FIXED: [&[i64]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
pub const SAMPLE_RATES: [u32; 11] = [
    88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
];

pub struct StreamInfo {
    pub rate: u32,
    pub bits: u8,
    pub channels: usize,
    pub samples: u64,
    pub min_block: usize,
    pub max_block: usize,
    pub min_frame: usize,
    pub max_frame: usize,
    pub md5: [u8; 16],
}

impl StreamInfo {
    pub fn read(body: &[u8]) -> io::Result<Self> {
        if body.len() != 34 {
            return Err(invalid("invalid FLAC STREAMINFO length"));
        }
        let min_block = usize::from(u16::from_be_bytes(body[..2].try_into().unwrap()));
        let max_block = usize::from(u16::from_be_bytes(body[2..4].try_into().unwrap()));
        let min_frame = u24(&body[4..7]);
        let max_frame = u24(&body[7..10]);
        let packed = u64::from_be_bytes(body[10..18].try_into().unwrap());
        let rate = (packed >> 44) as u32;
        let channels = ((packed >> 41) & 7) as usize + 1;
        let bits = ((packed >> 36) & 31) as u8 + 1;
        let samples = packed & ((1 << 36) - 1);
        if min_block < 16
            || min_block > max_block
            || (max_frame != 0 && min_frame > max_frame)
            || rate == 0
            || bits < 4
        {
            return Err(invalid("invalid FLAC stream parameters"));
        }
        Ok(Self {
            rate,
            bits,
            channels,
            samples,
            min_block,
            max_block,
            min_frame,
            max_frame,
            md5: body[18..].try_into().unwrap(),
        })
    }
}

pub fn u24(bytes: &[u8]) -> usize {
    usize::from(bytes[0]) << 16 | usize::from(bytes[1]) << 8 | usize::from(bytes[2])
}

pub struct Frame {
    pub channels: Vec<Vec<i64>>,
    pub number: u64,
    pub variable: bool,
    pub block: usize,
    pub header: usize,
    pub len: usize,
}

struct FrameHeader {
    assignment: u8,
    bits: u8,
    number: u64,
    variable: bool,
    block: usize,
    len: usize,
}

impl FrameHeader {
    fn read(data: &[u8], info: &StreamInfo) -> io::Result<Self> {
        let bad = || invalid("invalid FLAC frame header");
        let sync = data.get(..4).ok_or_else(bad)?;
        if sync[0] != 0xff || sync[1] & 0xfe != 0xf8 || sync[3] & 1 != 0 {
            return Err(bad());
        }
        let variable = sync[1] & 1 != 0;
        let assignment = sync[3] >> 4;
        let channels = match assignment {
            0..=7 => usize::from(assignment + 1),
            8..=10 => 2,
            _ => return Err(bad()),
        };
        let bits = [info.bits, 8, 12, 0, 16, 20, 24, 32][usize::from((sync[3] >> 1) & 7)];
        if channels != info.channels || bits == 0 || bits != info.bits {
            return Err(invalid("FLAC frame changes channel count or bit depth"));
        }
        let mut head = &data[4..];
        let number = coded_number(&mut head)?;
        if !variable && number >= (1 << 31) {
            return Err(bad());
        }
        let block = match sync[2] >> 4 {
            0 => return Err(bad()),
            1 => 192,
            code @ 2..=5 => 144 << code,
            6 => usize::from(take::<1>(&mut head)?[0]) + 1,
            7 => usize::from(u16::from_be_bytes(take(&mut head)?)) + 1,
            code => 1 << code,
        };
        let rate = match sync[2] & 15 {
            0 => info.rate,
            code @ 1..=11 => SAMPLE_RATES[usize::from(code - 1)],
            12 => u32::from(take::<1>(&mut head)?[0]) * 1000,
            code @ 13..=14 => {
                let value = u32::from(u16::from_be_bytes(take(&mut head)?));
                if code == 13 {
                    value
                } else {
                    value * 10
                }
            }
            _ => return Err(bad()),
        };
        if rate != info.rate || block > info.max_block {
            return Err(invalid(
                "FLAC frame changes sample rate or exceeds its block limit",
            ));
        }
        let len = data.len() - head.len() + 1;
        if take::<1>(&mut head)?[0] != crc8(&data[..len - 1]) {
            return Err(invalid("invalid FLAC frame header CRC"));
        }
        Ok(Self {
            assignment,
            bits,
            number,
            variable,
            block,
            len,
        })
    }
}

impl Frame {
    pub fn read(data: &[u8], info: &StreamInfo) -> io::Result<Self> {
        let header = FrameHeader::read(data, info)?;
        let FrameHeader {
            assignment,
            bits,
            block,
            ..
        } = header;
        let mut reader = Reader::new(&data[header.len..]);
        let mut pcm = Vec::with_capacity(info.channels);
        for channel in 0..info.channels {
            let side = matches!((assignment, channel), (8 | 10, 1) | (9, 0));
            pcm.push(subframe(&mut reader, block, bits + u8::from(side))?);
        }
        if assignment >= 8 {
            let (left, right) = pcm.split_at_mut(1);
            for (a, b) in left[0].iter_mut().zip(&mut right[0]) {
                (*a, *b) = match assignment {
                    8 => (*a, *a - *b),
                    9 => (*a + *b, *b),
                    _ => {
                        let mid = 2 * *a + (*b & 1);
                        ((mid + *b) >> 1, (mid - *b) >> 1)
                    }
                };
                if !fits(*a, bits) || !fits(*b, bits) {
                    return Err(invalid("FLAC stereo sample out of range"));
                }
            }
        }
        let end = header.len + reader.finish()?;
        check_frame_crc(data, end)?;
        Ok(Self {
            channels: pcm,
            number: header.number,
            variable: header.variable,
            block,
            header: header.len,
            len: end + 2,
        })
    }

    pub fn verify_silence(
        data: &[u8],
        info: &StreamInfo,
        block: usize,
        number: u32,
    ) -> io::Result<()> {
        let header = FrameHeader::read(data, info)?;
        // The encoder emits one constant subframe of zero per channel, without wasted bits.
        let end = header.len + info.channels * (1 + usize::from(header.bits / 8));
        if header.variable
            || header.number != u64::from(number)
            || header.block != block
            || usize::from(header.assignment) + 1 != info.channels
            || !header.bits.is_multiple_of(8)
            || data.len() != end + 2
            || data[header.len..end].iter().any(|&byte| byte != 0)
        {
            return Err(invalid("native FLAC frame changed silent samples"));
        }
        check_frame_crc(data, end)
    }
}

fn check_frame_crc(data: &[u8], end: usize) -> io::Result<()> {
    let footer = data
        .get(end..end + 2)
        .ok_or_else(|| invalid("truncated FLAC frame CRC"))?;
    if u16::from_be_bytes(footer.try_into().unwrap()) != crc16(&data[..end]) {
        return Err(invalid("invalid FLAC frame CRC"));
    }
    Ok(())
}

#[test]
fn silence_verifier_rejects_a_nonzero_constant_with_valid_crc() {
    let info = StreamInfo {
        rate: 96_000,
        bits: 24,
        channels: 2,
        samples: 4096,
        min_block: 4096,
        max_block: 4096,
        min_frame: 0,
        max_frame: 0,
        md5: [0; 16],
    };
    let mut data = super::encode::from_silence(4096, 0, &info);
    assert!(Frame::verify_silence(&data, &info, 4096, 0).is_ok());
    assert!(Frame::verify_silence(&data, &info, 4096, 1).is_err());
    let end = data.len() - 2;
    data[end - 1] = 1;
    let crc = crc16(&data[..end]).to_be_bytes();
    data[end..].copy_from_slice(&crc);
    assert_eq!(Frame::read(&data, &info).unwrap().channels[1][0], 1);
    assert!(Frame::verify_silence(&data, &info, 4096, 0).is_err());
}

fn take<const N: usize>(bytes: &mut &[u8]) -> io::Result<[u8; N]> {
    let (head, tail) = bytes
        .split_at_checked(N)
        .ok_or_else(|| invalid("truncated FLAC frame header"))?;
    *bytes = tail;
    Ok(head.try_into().unwrap())
}

fn coded_number(bytes: &mut &[u8]) -> io::Result<u64> {
    const MINIMUM: [u64; 8] = [
        0,
        0,
        0x80,
        0x800,
        0x1_0000,
        0x20_0000,
        0x400_0000,
        0x8000_0000,
    ];
    let first = take::<1>(bytes)?[0];
    let length = first.leading_ones() as usize;
    if length == 0 {
        return Ok(u64::from(first));
    }
    if !(2..=7).contains(&length) {
        return Err(invalid("invalid FLAC frame number"));
    }
    let mut value = u64::from(first & (0x7f >> length));
    for _ in 1..length {
        let byte = take::<1>(bytes)?[0];
        if byte & 0xc0 != 0x80 {
            return Err(invalid("invalid FLAC frame number continuation"));
        }
        value = (value << 6) | u64::from(byte & 63);
    }
    if value < MINIMUM[length] {
        return Err(invalid("overlong FLAC frame number"));
    }
    Ok(value)
}

fn subframe(reader: &mut Reader<'_>, block: usize, bits: u8) -> io::Result<Vec<i64>> {
    let tag = reader.get(8)? as u8;
    if tag & 0x80 != 0 {
        return Err(invalid("reserved FLAC subframe header bit"));
    }
    let wasted = if tag & 1 == 1 {
        reader.unary(u32::from(bits - 2))? as u8 + 1
    } else {
        0
    };
    let bits = bits - wasted;
    let kind = tag >> 1;
    let mut samples = Vec::with_capacity(block);
    match kind {
        0 => samples.resize(block, reader.signed(bits)?),
        1 => {
            for _ in 0..block {
                samples.push(reader.signed(bits)?);
            }
        }
        8..=12 | 32..=63 => {
            let fixed = kind < 32;
            let order = usize::from(if fixed { kind - 8 } else { kind - 31 });
            if order >= block {
                return Err(invalid("FLAC predictor order exceeds its block"));
            }
            for _ in 0..order {
                samples.push(reader.signed(bits)?);
            }
            let mut lpc = [0; 32];
            let (coefficients, shift) = if fixed {
                (FIXED[order], 0)
            } else {
                let precision = reader.get(4)? as u8 + 1;
                let shift = reader.signed(5)?;
                if precision == 16 || shift < 0 {
                    return Err(invalid("invalid FLAC linear predictor"));
                }
                for coefficient in &mut lpc[..order] {
                    *coefficient = reader.signed(precision)?;
                }
                (&lpc[..order], shift as u8)
            };
            read_residual(reader, &mut samples, block, bits, coefficients, shift)?;
        }
        _ => return Err(invalid("reserved FLAC subframe type")),
    }
    if wasted != 0 {
        for sample in &mut samples {
            *sample <<= wasted;
        }
    }
    Ok(samples)
}

fn read_residual(
    reader: &mut Reader<'_>,
    samples: &mut Vec<i64>,
    block: usize,
    bits: u8,
    coefficients: &[i64],
    shift: u8,
) -> io::Result<()> {
    let width = match reader.get(2)? {
        0 => 4,
        1 => 5,
        _ => return Err(invalid("reserved FLAC residual coding method")),
    };
    let partitions = 1 << reader.get(4)?;
    let stride = block / partitions;
    let order = coefficients.len();
    if block % partitions != 0 || stride <= order {
        return Err(invalid("inconsistent FLAC residual partitions"));
    }
    let escape = (1 << width) - 1;
    for partition in 0..partitions {
        let parameter = reader.get(width)? as u8;
        let raw = parameter == escape;
        let rice = if raw { reader.get(5)? as u8 } else { parameter };
        let end = (partition + 1) * stride;
        while samples.len() < end {
            let residual = if raw {
                reader.signed(rice)?
            } else {
                unfold(reader.rice(rice)?)
            };
            let value = predict(samples, coefficients, shift) + residual;
            if !fits(value, bits) {
                return Err(invalid("FLAC predicted sample out of range"));
            }
            samples.push(value);
        }
    }
    Ok(())
}

#[inline]
pub fn predict(history: &[i64], coefficients: &[i64], shift: u8) -> i64 {
    coefficients
        .iter()
        .zip(history[history.len() - coefficients.len()..].iter().rev())
        .map(|(&weight, &sample)| weight * sample)
        .sum::<i64>()
        >> shift
}

fn fits(sample: i64, bits: u8) -> bool {
    matches!(sample >> (bits - 1), -1 | 0)
}

pub fn unfold(folded: u32) -> i64 {
    i64::from(folded >> 1) ^ -i64::from(folded & 1)
}
