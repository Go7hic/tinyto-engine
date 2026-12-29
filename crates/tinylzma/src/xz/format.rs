use std::io;

use super::{invalid, take, take_byte};
use crate::crc::{crc32, crc64};

const HEADER_MAGIC: [u8; 6] = [0xfd, b'7', b'z', b'X', b'Z', 0];
const MAX_BLOCKS: usize = 1024;
const MAX_STREAMS: usize = 128;

#[derive(Clone, Copy)]
pub(super) enum Check {
    None,
    Crc32,
    Crc64,
}

impl Check {
    fn from_flags(flags: &[u8]) -> io::Result<Self> {
        match flags {
            [0, 0] => Ok(Self::None),
            [0, 1] => Ok(Self::Crc32),
            [0, 4] => Ok(Self::Crc64),
            _ => Err(invalid("unsupported XZ stream flags or integrity check")),
        }
    }

    pub(super) fn size(self) -> usize {
        match self {
            Self::None => 0,
            Self::Crc32 => 4,
            Self::Crc64 => 8,
        }
    }

    pub(super) fn calculate(self, payload: &[u8]) -> [u8; 8] {
        match self {
            Self::None => [0; 8],
            Self::Crc32 => {
                let mut result = [0; 8];
                result[..4].copy_from_slice(&crc32(payload).to_le_bytes());
                result
            }
            Self::Crc64 => crc64(payload).to_le_bytes(),
        }
    }

    pub(super) fn verify(self, payload: &[u8], check: &[u8]) -> io::Result<()> {
        if check == &self.calculate(payload)[..self.size()] {
            Ok(())
        } else {
            Err(invalid("XZ block checksum mismatch"))
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Record {
    unpadded: usize,
    pub(super) decoded: usize,
}

impl Record {
    fn padded(self) -> usize {
        self.unpadded.next_multiple_of(4)
    }
}

pub(super) struct Stream<'a> {
    pub(super) source: &'a [u8],
    pub(super) header: &'a [u8],
    pub(super) blocks: &'a [u8],
    pub(super) records: Vec<Record>,
    pub(super) check: Check,
    pub(super) padding: &'a [u8],
}

pub(super) fn streams(mut source: &[u8]) -> io::Result<Vec<Stream<'_>>> {
    let mut streams = Vec::new();
    let mut block_count = 0;
    if source.is_empty() {
        return Err(invalid("empty XZ file"));
    }
    // The footer points to the index, whose records locate every preceding block.
    while !source.is_empty() {
        if streams.len() == MAX_STREAMS {
            return Err(invalid("XZ file exceeds the stream budget"));
        }
        let padding_len = source.iter().rev().take_while(|&&byte| byte == 0).count();
        if padding_len % 4 != 0 {
            return Err(invalid("invalid XZ stream padding"));
        }
        let end = source.len() - padding_len;
        let footer_start = end
            .checked_sub(12)
            .ok_or_else(|| invalid("truncated XZ footer"))?;
        let footer = &source[footer_start..end];
        if footer[10..] != *b"YZ" || footer[..4] != crc32(&footer[4..10]).to_le_bytes() {
            return Err(invalid("invalid XZ stream footer"));
        }
        let check = Check::from_flags(&footer[8..10])?;
        let backward = u32::from_le_bytes(footer[4..8].try_into().unwrap()) as u64;
        let index_len =
            usize::try_from((backward + 1) * 4).map_err(|_| invalid("oversized XZ index"))?;
        let index_start = footer_start
            .checked_sub(index_len)
            .ok_or_else(|| invalid("truncated XZ index"))?;
        let records = read_index(&source[index_start..footer_start], MAX_BLOCKS - block_count)?;
        block_count += records.len();
        let blocks_len = records
            .iter()
            .try_fold(0usize, |total, record| total.checked_add(record.padded()))
            .ok_or_else(|| invalid("oversized XZ block index"))?;
        let blocks_start = index_start
            .checked_sub(blocks_len)
            .ok_or_else(|| invalid("truncated XZ blocks"))?;
        let start = blocks_start
            .checked_sub(12)
            .ok_or_else(|| invalid("truncated XZ header"))?;
        let header = &source[start..blocks_start];
        if header[..6] != HEADER_MAGIC
            || header[6..8] != footer[8..10]
            || header[8..] != crc32(&header[6..8]).to_le_bytes()
        {
            return Err(invalid("invalid XZ stream header"));
        }
        streams.push(Stream {
            source: &source[start..],
            header,
            blocks: &source[blocks_start..index_start],
            records,
            check,
            padding: &source[end..],
        });
        source = &source[..start];
    }
    streams.reverse();
    Ok(streams)
}

fn read_index(index: &[u8], budget: usize) -> io::Result<Vec<Record>> {
    let crc_offset = index.len() - 4;
    if index[crc_offset..] != crc32(&index[..crc_offset]).to_le_bytes() {
        return Err(invalid("XZ index checksum mismatch"));
    }
    let mut fields = &index[..crc_offset];
    if take_byte(&mut fields)? != 0 {
        return Err(invalid("invalid XZ index indicator"));
    }
    let count = read_vli(&mut fields)?;
    if count > budget {
        return Err(invalid("XZ file exceeds the block budget"));
    }
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let unpadded = read_vli(&mut fields)?;
        let decoded = read_vli(&mut fields)?;
        if !(5..=usize::MAX - 3).contains(&unpadded) {
            return Err(invalid("invalid XZ indexed block size"));
        }
        records.push(Record { unpadded, decoded });
    }
    if fields.len() > 3 || fields.iter().any(|&byte| byte != 0) {
        return Err(invalid("invalid XZ index padding"));
    }
    Ok(records)
}

pub(super) struct Block<'a> {
    pub(super) source: &'a [u8],
    pub(super) encoded: &'a [u8],
    pub(super) integrity: &'a [u8],
    pub(super) dictionary: usize,
    pub(super) delta_distance: Option<u16>,
    flags: u8,
    dictionary_property: u8,
}

impl<'a> Block<'a> {
    pub(super) fn read(blocks: &mut &'a [u8], record: Record, check: Check) -> io::Result<Self> {
        let source = take(blocks, record.padded())?;
        let header_size = (usize::from(source[0]) + 1) * 4;
        let data_end = record
            .unpadded
            .checked_sub(check.size())
            .ok_or_else(|| invalid("invalid XZ block size"))?;
        if header_size < 8 || data_end <= header_size {
            return Err(invalid("invalid XZ block header size"));
        }
        let crc_offset = header_size - 4;
        if source[crc_offset..header_size] != crc32(&source[..crc_offset]).to_le_bytes() {
            return Err(invalid("XZ block header checksum mismatch"));
        }
        let encoded = &source[header_size..data_end];
        let flags = source[1];
        if flags & 0x3c != 0 {
            return Err(invalid("reserved XZ block flags"));
        }
        let mut fields = &source[2..crc_offset];
        if flags & 0x40 != 0 && read_vli(&mut fields)? != encoded.len() {
            return Err(invalid("XZ block compressed size differs from the index"));
        }
        if flags & 0x80 != 0 && read_vli(&mut fields)? != record.decoded {
            return Err(invalid("XZ block decoded size differs from the index"));
        }
        let delta_distance = match flags & 3 {
            0 => None,
            1 if read_vli(&mut fields)? == 0x03 && read_vli(&mut fields)? == 1 => {
                Some(u16::from(take_byte(&mut fields)?) + 1)
            }
            _ => return Err(invalid("XZ block uses an unsupported filter chain")),
        };
        if read_vli(&mut fields)? != 0x21 || read_vli(&mut fields)? != 1 {
            return Err(invalid("XZ block requires an unsupported filter"));
        }
        let dictionary_property = take_byte(&mut fields)?;
        if dictionary_property > 40 {
            return Err(invalid("invalid LZMA2 dictionary property"));
        }
        let dictionary = dictionary_size(dictionary_property);
        if fields
            .iter()
            .chain(&source[data_end..source.len() - check.size()])
            .any(|&byte| byte != 0)
        {
            return Err(invalid("invalid XZ block padding"));
        }
        let integrity = &source[source.len() - check.size()..];
        Ok(Self {
            source,
            encoded,
            integrity,
            dictionary,
            delta_distance,
            flags,
            dictionary_property,
        })
    }

    pub(super) fn write(
        &self,
        encoded: &[u8],
        decoded: usize,
        dictionary: usize,
        integrity: &[u8],
    ) -> (Vec<u8>, Record) {
        let mut block = vec![0, self.flags];
        if self.flags & 0x40 != 0 {
            put_vli(&mut block, encoded.len());
        }
        if self.flags & 0x80 != 0 {
            put_vli(&mut block, decoded);
        }
        if let Some(distance) = self.delta_distance {
            block.extend([0x03, 1, (distance - 1) as u8]);
        }
        let property = (self.dictionary_property..=40)
            .find(|&property| dictionary_size(property) >= dictionary)
            .unwrap_or(40);
        block.extend([0x21, 1, property]);
        pad(&mut block);
        block[0] = (block.len() / 4) as u8;
        block.extend_from_slice(&crc32(&block).to_le_bytes());
        block.extend_from_slice(encoded);
        let unpadded = block.len() + integrity.len();
        pad(&mut block);
        block.extend_from_slice(integrity);
        (block, Record { unpadded, decoded })
    }
}

fn dictionary_size(property: u8) -> usize {
    if property == 40 {
        u32::MAX as usize
    } else {
        (2 + usize::from(property & 1)) << (property / 2 + 11)
    }
}

pub(super) fn finish_stream(
    output: &mut Vec<u8>,
    records: &[Record],
    flags: &[u8],
    padding: &[u8],
) {
    let start = output.len();
    output.push(0);
    put_vli(output, records.len());
    for record in records {
        put_vli(output, record.unpadded);
        put_vli(output, record.decoded);
    }
    pad(output);
    output.extend_from_slice(&crc32(&output[start..]).to_le_bytes());
    let backward = ((output.len() - start) / 4 - 1) as u32;
    let mut footer = [0; 12];
    footer[4..8].copy_from_slice(&backward.to_le_bytes());
    footer[8..10].copy_from_slice(flags);
    footer[10..12].copy_from_slice(b"YZ");
    let crc = crc32(&footer[4..10]);
    footer[..4].copy_from_slice(&crc.to_le_bytes());
    output.extend_from_slice(&footer);
    output.extend_from_slice(padding);
}

fn pad(output: &mut Vec<u8>) {
    output.resize(output.len().next_multiple_of(4), 0);
}

fn read_vli(input: &mut &[u8]) -> io::Result<usize> {
    let mut value = 0u64;
    for shift in (0..63).step_by(7) {
        let byte = take_byte(input)?;
        value |= u64::from(byte & 127) << shift;
        if byte < 128 {
            if byte == 0 && shift != 0 {
                return Err(invalid("noncanonical XZ variable-length integer"));
            }
            return usize::try_from(value)
                .map_err(|_| invalid("XZ size exceeds the platform range"));
        }
    }
    Err(invalid("oversized XZ variable-length integer"))
}

fn put_vli(output: &mut Vec<u8>, mut value: usize) {
    while value >= 128 {
        output.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    output.push(value as u8);
}
