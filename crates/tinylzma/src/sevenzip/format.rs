use std::io;

use crate::invalid;
use crate::{crc::crc32, lzma};

const SIGNATURE: [u8; 6] = [b'7', b'z', 0xbc, 0xaf, 0x27, 0x1c];
const START: usize = 32;
const MAX_HEADER: usize = 4 << 20;
const MAX_FOLDERS: usize = 2048;
const MAX_FILES: usize = 16_384;

const END: u8 = 0;
const HEADER: u8 = 1;
const MAIN_STREAMS: u8 = 4;
const FILES: u8 = 5;
const PACK: u8 = 6;
const UNPACK: u8 = 7;
const SUBSTREAMS: u8 = 8;
const SIZE: u8 = 9;
const CRC: u8 = 10;
const FOLDER: u8 = 11;
const UNPACK_SIZE: u8 = 12;
const STREAM_COUNT: u8 = 13;
const ENCODED_HEADER: u8 = 0x17;

#[derive(Clone, Copy)]
pub(super) enum Method {
    Copy,
    Lzma1([u8; 5]),
    Lzma2(u8),
}

impl Method {
    pub(super) fn dictionary(self) -> usize {
        match self {
            Self::Copy => 0,
            Self::Lzma1(p) => u32::from_le_bytes(p[1..].try_into().unwrap()).max(4096) as usize,
            Self::Lzma2(p) => lzma::dictionary_size(p).unwrap(),
        }
    }

    fn read(input: &mut Reader<'_>) -> io::Result<Self> {
        if input.number()? != 1 {
            return Err(invalid("7z coder chains are unsupported"));
        }
        let flags = input.byte()?;
        if flags & 0xd0 != 0 || flags & 15 == 0 {
            return Err(invalid("unsupported 7z coder flags"));
        }
        let id = input.take((flags & 15) as usize)?;
        let properties = if flags & 0x20 != 0 {
            let len = input.number()?;
            input.take(len)?
        } else {
            &[]
        };
        match (id, properties) {
            ([0], []) => Ok(Self::Copy),
            ([3, 1, 1], [lc, a, b, c, d]) => Ok(Self::Lzma1([*lc, *a, *b, *c, *d])),
            ([0x21], [p @ 0..=40]) => Ok(Self::Lzma2(*p)),
            _ => Err(invalid("unsupported 7z compression method")),
        }
    }

    fn write(self, out: &mut Vec<u8>) {
        out.push(1); // One coder with one input and one output.
        match self {
            Self::Copy => out.extend_from_slice(&[1, 0]),
            Self::Lzma1(properties) => {
                out.extend_from_slice(&[0x23, 3, 1, 1, 5]);
                out.extend_from_slice(&properties);
            }
            Self::Lzma2(property) => out.extend_from_slice(&[0x21, 0x21, 1, property]),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Substream {
    pub(super) size: usize,
    pub(super) crc: Option<u32>,
}

#[derive(Clone)]
pub(super) struct Folder {
    pub(super) method: Method,
    pub(super) packed: usize,
    pub(super) unpacked: usize,
    pub(super) packed_crc: Option<u32>,
    pub(super) unpacked_crc: Option<u32>,
    pub(super) streams: Vec<Substream>,
}

impl Folder {
    pub(super) fn decode(&self, data: &[u8], tokens: bool) -> io::Result<lzma::Payload> {
        if self.packed_crc.is_some_and(|crc| crc32(data) != crc) {
            return Err(invalid("7z packed stream checksum mismatch"));
        }
        let payload = match self.method {
            Method::Copy if data.len() == self.unpacked => lzma::Payload {
                bytes: data.to_vec(),
                tokens: Vec::new(),
                first_properties: None,
            },
            Method::Copy => return Err(invalid("7z stored stream size mismatch")),
            Method::Lzma1(properties) => {
                lzma::decode_lzma1(data, self.unpacked, &properties, tokens)?
            }
            Method::Lzma2(_) => {
                lzma::decode(data, self.unpacked, self.method.dictionary(), tokens)?
            }
        };
        if self
            .unpacked_crc
            .is_some_and(|crc| crc32(&payload.bytes) != crc)
        {
            return Err(invalid("7z folder checksum mismatch"));
        }
        let mut remaining = payload.bytes.as_slice();
        for stream in &self.streams {
            let (data, rest) = remaining
                .split_at_checked(stream.size)
                .ok_or_else(|| invalid("7z substream exceeds its folder"))?;
            if stream.crc != self.unpacked_crc || self.streams.len() != 1 {
                if stream.crc.is_some_and(|crc| crc32(data) != crc) {
                    return Err(invalid("7z file checksum mismatch"));
                }
            }
            remaining = rest;
        }
        if !remaining.is_empty() {
            return Err(invalid("7z folder contains excess decoded bytes"));
        }
        Ok(payload)
    }
}

pub(super) struct Frame<'a> {
    pub(super) version: [u8; 2],
    pub(super) data: &'a [u8],
    next: &'a [u8],
}

impl<'a> Frame<'a> {
    pub(super) fn read(source: &'a [u8]) -> io::Result<Self> {
        let (start, rest) = source
            .split_at_checked(START)
            .ok_or_else(|| invalid("truncated 7z signature header"))?;
        if start[..6] != SIGNATURE
            || start[6] != 0
            || start[7] > 4
            || start[8..12] != crc32(&start[12..32]).to_le_bytes()
        {
            return Err(invalid("invalid 7z signature header"));
        }
        let offset = checked_size(u64::from_le_bytes(start[12..20].try_into().unwrap()))?;
        let size = checked_size(u64::from_le_bytes(start[20..28].try_into().unwrap()))?;
        let (data, next) = rest
            .split_at_checked(offset)
            .ok_or_else(|| invalid("7z next-header offset exceeds the file"))?;
        if size != next.len() || size > MAX_HEADER || start[28..32] != crc32(next).to_le_bytes() {
            return Err(invalid("7z next-header size or checksum mismatch"));
        }
        Ok(Self {
            version: [start[6], start[7]],
            data,
            next,
        })
    }

    pub(super) fn header(&self) -> io::Result<(Vec<u8>, &'a [u8])> {
        let mut reader = Reader(self.next);
        match reader.byte()? {
            HEADER => Ok((self.next.to_vec(), self.data)),
            ENCODED_HEADER => {
                let (offset, folders) = read_streams(&mut reader)?;
                if folders.len() != 1 || !reader.0.is_empty() {
                    return Err(invalid("unsupported 7z encoded header layout"));
                }
                let folder = &folders[0];
                let (main, encoded) = self
                    .data
                    .split_at_checked(offset)
                    .ok_or_else(|| invalid("invalid 7z encoded-header offset"))?;
                if encoded.len() != folder.packed
                    || folder.unpacked > MAX_HEADER
                    || folder.streams.len() != 1
                {
                    return Err(invalid("7z encoded header exceeds its bounds"));
                }
                let payload = folder.decode(encoded, false)?;
                Ok((payload.bytes, main))
            }
            _ => Err(invalid("unsupported 7z next-header type")),
        }
    }
}

pub(super) fn write_frame(out: &mut [u8], version: [u8; 2], next: &[u8]) {
    let offset = out.len() - START;
    out[..6].copy_from_slice(&SIGNATURE);
    out[6..8].copy_from_slice(&version);
    out[12..20].copy_from_slice(&(offset as u64).to_le_bytes());
    out[20..28].copy_from_slice(&(next.len() as u64).to_le_bytes());
    out[28..32].copy_from_slice(&crc32(next).to_le_bytes());
    let check = crc32(&out[12..32]);
    out[8..12].copy_from_slice(&check.to_le_bytes());
}

pub(super) fn main_header(header: &[u8], data_size: usize) -> io::Result<(Vec<Folder>, &[u8])> {
    let mut input = Reader(header);
    input.expect(HEADER)?;
    // Additional or external metadata streams can refer to packed offsets.
    input.expect(MAIN_STREAMS)?;
    let (offset, folders) = read_streams(&mut input)?;
    if offset != 0
        || folders
            .iter()
            .try_fold(0usize, |n, folder| n.checked_add(folder.packed))
            != Some(data_size)
    {
        return Err(invalid("7z streams do not cover the packed data area"));
    }
    let files = input.0;
    let count = folders.iter().map(|folder| folder.streams.len()).sum();
    validate_files(&mut input, count)?;
    input.expect(END)?;
    if !input.0.is_empty() {
        return Err(invalid("7z header has trailing data"));
    }
    Ok((folders, files))
}

fn read_streams(input: &mut Reader<'_>) -> io::Result<(usize, Vec<Folder>)> {
    input.expect(PACK)?;
    let offset = input.number()?;
    let count = input.number()?;
    if count == 0 || count > MAX_FOLDERS {
        return Err(invalid("7z folder count exceeds the budget"));
    }
    input.expect(SIZE)?;
    let packed: Vec<_> = (0..count)
        .map(|_| input.number())
        .collect::<io::Result<_>>()?;
    let packed_crcs = read_optional_crcs(input, count)?;
    input.expect(END)?;
    input.expect(UNPACK)?;
    input.expect(FOLDER)?;
    if input.number()? != count || input.byte()? != 0 {
        return Err(invalid(
            "7z folder layout does not match the packed streams",
        ));
    }
    let methods: Vec<_> = (0..count)
        .map(|_| Method::read(input))
        .collect::<io::Result<_>>()?;
    input.expect(UNPACK_SIZE)?;
    let unpacked: Vec<_> = (0..count)
        .map(|_| input.number())
        .collect::<io::Result<_>>()?;
    let unpacked_crcs = read_optional_crcs(input, count)?;
    input.expect(END)?;
    let mut folders: Vec<_> = (0..count)
        .map(|i| Folder {
            method: methods[i],
            packed: packed[i],
            unpacked: unpacked[i],
            packed_crc: packed_crcs[i],
            unpacked_crc: unpacked_crcs[i],
            streams: vec![Substream {
                size: unpacked[i],
                crc: unpacked_crcs[i],
            }],
        })
        .collect();
    if input.consume(SUBSTREAMS) {
        read_substreams(input, &mut folders)?;
    }
    input.expect(END)?;
    Ok((offset, folders))
}

fn read_substreams(input: &mut Reader<'_>, folders: &mut [Folder]) -> io::Result<()> {
    let mut counts = vec![1; folders.len()];
    if input.consume(STREAM_COUNT) {
        let mut budget = MAX_FILES;
        for count in &mut counts {
            *count = input.number()?;
            if *count == 0 || *count > budget {
                return Err(invalid("7z file-stream count exceeds the budget"));
            }
            budget -= *count;
        }
    }
    let sizes = input.consume(SIZE);
    for (folder, count) in folders.iter_mut().zip(counts) {
        if count > 1 && !sizes {
            return Err(invalid("7z lacks sizes for solid files"));
        }
        let mut remaining = folder.unpacked;
        folder.streams.clear();
        for _ in 1..count {
            let size = input.number()?;
            remaining = remaining
                .checked_sub(size)
                .ok_or_else(|| invalid("invalid 7z substream size"))?;
            folder.streams.push(Substream { size, crc: None });
        }
        folder.streams.push(Substream {
            size: remaining,
            crc: None,
        });
    }
    let count = folders
        .iter()
        .filter(|folder| needs_stream_crc(folder))
        .map(|folder| folder.streams.len())
        .sum();
    let crcs = read_optional_crcs(input, count)?;
    let mut crcs = crcs.into_iter();
    for folder in folders {
        if needs_stream_crc(folder) {
            for stream in &mut folder.streams {
                stream.crc = crcs.next().unwrap();
            }
        } else {
            folder.streams[0].crc = folder.unpacked_crc;
        }
    }
    input.expect(END)
}

fn needs_stream_crc(folder: &Folder) -> bool {
    folder.streams.len() != 1 || folder.unpacked_crc.is_none()
}

fn read_optional_crcs(input: &mut Reader<'_>, count: usize) -> io::Result<Vec<Option<u32>>> {
    if !input.consume(CRC) {
        return Ok(vec![None; count]);
    }
    let defined = input.flags(count)?;
    defined
        .into_iter()
        .map(|defined| {
            if defined {
                Ok(Some(u32::from_le_bytes(input.take(4)?.try_into().unwrap())))
            } else {
                Ok(None)
            }
        })
        .collect()
}

fn validate_files(input: &mut Reader<'_>, expected_streams: usize) -> io::Result<()> {
    input.expect(FILES)?;
    let count = input.number()?;
    if count > MAX_FILES {
        return Err(invalid("7z file count exceeds the budget"));
    }
    let mut empty = 0;
    let mut seen = [false; 26];
    while !input.consume(END) {
        let id = input.byte()?;
        let size = input.number()?;
        let data = input.take(size)?;
        let mut property = Reader(data);
        let Some(duplicate) = seen.get_mut(id as usize) else {
            return Err(invalid("unknown 7z file property"));
        };
        if *duplicate && id != 0x19 {
            return Err(invalid("repeated 7z file property"));
        }
        *duplicate = true;
        match id {
            0x0e => {
                empty = property
                    .bitset(count)?
                    .into_iter()
                    .filter(|&value| value)
                    .count()
            }
            0x0f | 0x10 => {
                property.bitset(empty)?;
            }
            0x11 => {
                property.expect(0)?;
                let names = property.0.chunks_exact(2);
                if !names.remainder().is_empty()
                    || !property.0.ends_with(&[0, 0])
                    || names.filter(|&unit| unit == [0, 0]).count() != count
                {
                    return Err(invalid("invalid 7z file names"));
                }
                property.0 = &[];
            }
            0x12..=0x15 => {
                let width = if id == 0x15 { 4 } else { 8 };
                let defined = property.flags(count)?.into_iter().filter(|&v| v).count();
                property.expect(0)?;
                property.take(defined * width)?;
            }
            0x19 if data.iter().all(|&byte| byte == 0) => property.0 = &[],
            _ => return Err(invalid("unsupported 7z file metadata")),
        }
        if !property.0.is_empty() {
            return Err(invalid("7z file property has trailing bytes"));
        }
    }
    if count - empty != expected_streams || (count != 0 && !seen[0x11]) {
        return Err(invalid("7z file table does not match the folder streams"));
    }
    Ok(())
}

pub(super) fn write_streams(out: &mut Vec<u8>, position: usize, folders: &[Folder]) {
    out.push(PACK);
    put_number(out, position);
    put_number(out, folders.len());
    out.push(SIZE);
    for folder in folders {
        put_number(out, folder.packed);
    }
    write_crcs(out, folders.iter().map(|folder| folder.packed_crc));
    out.extend_from_slice(&[END, UNPACK, FOLDER]);
    put_number(out, folders.len());
    out.push(0);
    for folder in folders {
        folder.method.write(out);
    }
    out.push(UNPACK_SIZE);
    for folder in folders {
        put_number(out, folder.unpacked);
    }
    write_crcs(out, folders.iter().map(|folder| folder.unpacked_crc));
    out.extend_from_slice(&[END, SUBSTREAMS]);
    if folders.iter().any(|folder| folder.streams.len() > 1) {
        out.push(STREAM_COUNT);
        for folder in folders {
            put_number(out, folder.streams.len());
        }
        out.push(SIZE);
        for folder in folders {
            for stream in &folder.streams[..folder.streams.len() - 1] {
                put_number(out, stream.size);
            }
        }
    }
    write_crcs(
        out,
        folders
            .iter()
            .filter(|folder| needs_stream_crc(folder))
            .flat_map(|folder| folder.streams.iter().map(|stream| stream.crc)),
    );
    out.extend_from_slice(&[END, END]);
}

fn write_crcs(out: &mut Vec<u8>, checks: impl Iterator<Item = Option<u32>>) {
    let checks: Vec<_> = checks.collect();
    if checks.iter().all(Option::is_none) {
        return;
    }
    out.push(CRC);
    if checks.iter().all(Option::is_some) {
        out.push(1);
    } else {
        out.push(0);
        for chunk in checks.chunks(8) {
            out.push(chunk.iter().enumerate().fold(0u8, |bits, (i, crc)| {
                bits | (u8::from(crc.is_some()) << (7 - i))
            }));
        }
    }
    for crc in checks.into_iter().flatten() {
        out.extend_from_slice(&crc.to_le_bytes());
    }
}

fn checked_size(value: u64) -> io::Result<usize> {
    usize::try_from(value).map_err(|_| invalid("7z size exceeds the platform range"))
}

fn put_number(out: &mut Vec<u8>, value: usize) {
    let value = value as u64;
    for extra in 0..8 {
        if value < 1 << (7 * (extra + 1)) {
            out.push(((0xffu16 << (8 - extra)) as u8) | ((value >> (8 * extra)) as u8));
            out.extend_from_slice(&value.to_le_bytes()[..extra]);
            return;
        }
    }
    out.push(0xff);
    out.extend_from_slice(&value.to_le_bytes());
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, size: usize) -> io::Result<&'a [u8]> {
        let (data, tail) = self
            .0
            .split_at_checked(size)
            .ok_or_else(|| invalid("truncated 7z header"))?;
        self.0 = tail;
        Ok(data)
    }

    fn byte(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.0.first() == Some(&expected) {
            self.0 = &self.0[1..];
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: u8) -> io::Result<()> {
        if self.consume(expected) {
            Ok(())
        } else {
            Err(invalid("unrecognized 7z header structure"))
        }
    }

    fn number(&mut self) -> io::Result<usize> {
        let first = self.byte()?;
        let mut value = 0u64;
        for extra in 0..8 {
            let mask = 0x80 >> extra;
            if first & mask == 0 {
                return checked_size(value | (u64::from(first & (mask - 1)) << (8 * extra)));
            }
            value |= u64::from(self.byte()?) << (8 * extra);
        }
        checked_size(value)
    }

    fn flags(&mut self, count: usize) -> io::Result<Vec<bool>> {
        match self.byte()? {
            1 => Ok(vec![true; count]),
            0 => self.bitset(count),
            _ => Err(invalid("invalid 7z defined-flags field")),
        }
    }

    fn bitset(&mut self, count: usize) -> io::Result<Vec<bool>> {
        let bytes = self.take(count.div_ceil(8))?;
        Ok((0..count)
            .map(|i| bytes[i / 8] & (0x80 >> (i % 8)) != 0)
            .collect())
    }
}
