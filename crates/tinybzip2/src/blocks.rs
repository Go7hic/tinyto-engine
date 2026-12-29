//! Native bzip2 member framing and block recompression.

use rayon::prelude::*;

use super::bits::{Reader, Writer};
use super::{entropy, invalid, io, transform};

const BLOCK: u64 = 0x3141_5926_5359;
const END: u64 = 0x1772_4538_5090;

pub(super) struct Member {
    pub(super) consumed: usize,
    pub(super) payload: Vec<u8>,
    pub(super) blocks: usize,
    pub(super) candidate: Option<Vec<u8>>,
}

#[derive(Clone, Copy)]
pub(super) enum Refinement {
    None,
    SingleBlock(usize),
    AllBlocks(usize),
}

enum Patch {
    Original,
    Rewritten {
        prefix_end: usize,
        encoded: Vec<u8>,
        bits: usize,
    },
}

struct DecodedBlock {
    start: usize,
    end: usize,
    crc: u32,
    bytes: Vec<u8>,
    patch: Patch,
}

const fn magic_tables() -> ([u16; 256], [u16; 256]) {
    let mut b1 = [0u16; 256];
    let mut b2 = [0u16; 256];
    let mut s = 0usize;
    while s < 8 {
        let block_1 = ((BLOCK >> (32 + s)) & 0xff) as usize;
        let block_2 = ((BLOCK >> (24 + s)) & 0xff) as usize;
        let end_1 = ((END >> (32 + s)) & 0xff) as usize;
        let end_2 = ((END >> (24 + s)) & 0xff) as usize;
        b1[block_1] |= 1u16 << s;
        b2[block_2] |= 1u16 << s;
        b1[end_1] |= 1u16 << (s + 8);
        b2[end_2] |= 1u16 << (s + 8);
        s += 1;
    }
    (b1, b2)
}

fn scan_block_starts(input: &[u8]) -> Vec<usize> {
    const TABLES: ([u16; 256], [u16; 256]) = magic_tables();
    let (b1_lut, b2_lut) = (&TABLES.0, &TABLES.1);
    let mut starts = Vec::new();
    let len = input.len();
    if len < 10 {
        return starts;
    }
    let total_bits = len * 8;
    // Start at byte 4 (bit 32), right after the 4-byte `BZh<level>` header.
    let last_i = len - 6;
    for i in 4..=last_i {
        let mask = b1_lut[usize::from(input[i + 1])] & b2_lut[usize::from(input[i + 2])];
        if mask == 0 {
            continue;
        }
        let word = if i + 8 <= len {
            u64::from_be_bytes(input[i..i + 8].try_into().unwrap())
        } else {
            let mut tail = [0u8; 8];
            let avail = len - i;
            tail[..avail].copy_from_slice(&input[i..]);
            u64::from_be_bytes(tail)
        };
        let block_mask = mask & 0xff;
        let end_mask = mask >> 8;
        let combined = block_mask | end_mask;
        for s in 0..8usize {
            if combined & (1u16 << s) == 0 {
                continue;
            }
            let bit_pos = i * 8 + s;
            if bit_pos + 48 > total_bits {
                continue;
            }
            let val = (word << s) >> 16;
            if (block_mask & (1u16 << s) != 0) && val == BLOCK {
                starts.push(bit_pos);
            } else if (end_mask & (1u16 << s) != 0) && val == END {
                return starts;
            }
        }
    }
    starts
}

pub(super) fn read(input: &[u8], limit: usize, refinement: Refinement) -> io::Result<Member> {
    let level = level(input)?;
    let capacity = usize::from(level) * 100_000;
    let mut payload = Vec::new();
    let mut combined = 0u32;
    let mut blocks = 0usize;
    let mut candidate =
        matches!(refinement, Refinement::AllBlocks(_)).then(|| Writer::new(input[..4].to_vec()));
    let mut single_block = None::<Block>;
    let workers = rayon::current_num_threads().max(1);
    let mut expected_pos = 32usize;

    // For multi-block members at any level (1..=9), scan block boundaries and
    // run Huffman decode + inverse BWT + CRC32 (+ AllBlocks refinement) in parallel.
    if workers > 1 && input.len() >= 1024 {
        let candidates = scan_block_starts(input);
        if candidates.len() >= 2 && candidates[0] == 32 {
            // Keep at most one decoded block in flight per worker so parallel batches stay
            // tightly bounded inside the shared decoded-byte budget.
            let batch_size = workers.max(2);
            let mut idx = 0usize;
            'parallel: while idx < candidates.len() {
                while idx < candidates.len() && candidates[idx] < expected_pos {
                    idx += 1;
                }
                if idx >= candidates.len() || candidates[idx] != expected_pos {
                    break;
                }
                let batch_end = (idx + batch_size).min(candidates.len());
                let batch = &candidates[idx..batch_end];
                let remaining_limit = limit - payload.len();
                let shared_budget = transform::SharedBudget::new(remaining_limit);
                let results: Vec<io::Result<DecodedBlock>> = batch
                    .par_iter()
                    .map(|&start| {
                        if shared_budget.is_exceeded() {
                            return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
                        }
                        let mut reader = Reader::with_position(input, start + 48);
                        let block = Block::read(&mut reader, start, capacity)?;
                        let mut bytes = Vec::new();
                        block.inflate_with_budget(
                            capacity,
                            &mut bytes,
                            remaining_limit,
                            Some(&shared_budget),
                        )?;
                        let patch = match refinement {
                            Refinement::AllBlocks(rounds) => {
                                block.refine_patch(capacity, bytes.len(), rounds)?
                            }
                            _ => Patch::Original,
                        };
                        Ok(DecodedBlock {
                            start: block.start,
                            end: block.end,
                            crc: block.crc,
                            bytes,
                            patch,
                        })
                    })
                    .collect();

                let mut progressed = false;
                for (offset, res) in results.into_iter().enumerate() {
                    let pos = batch[offset];
                    if pos < expected_pos {
                        continue;
                    }
                    if pos > expected_pos {
                        break;
                    }
                    let done = match res {
                        Ok(done) => done,
                        Err(_) if shared_budget.is_exceeded() => {
                            // Speculative blocks can temporarily hold unused bytes, including
                            // when the last block in the batch runs out. Drop this batch and
                            // resume at the first unverified block with the exact remaining limit.
                            break 'parallel;
                        }
                        Err(err) => return Err(err),
                    };
                    if done.bytes.len() > limit - payload.len() {
                        return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
                    }
                    payload.extend_from_slice(&done.bytes);
                    combined = combined.rotate_left(1) ^ done.crc;
                    if let Some(writer) = candidate.as_mut() {
                        apply_patch(writer, input, done.start, done.end, done.patch)?;
                    }
                    expected_pos = done.end;
                    blocks += 1;
                    idx = (batch_end - batch.len()) + offset + 1;
                    progressed = true;
                }
                if !progressed {
                    break;
                }
            }
        }
    }

    let mut reader = Reader::with_position(input, expected_pos);
    loop {
        let block_start = reader.bit_pos();
        match reader.get(48)? {
            END => {
                let expected = reader.get(32)? as u32;
                if expected != combined {
                    return Err(invalid("bzip2 combined CRC mismatch"));
                }
                let pad = (8 - reader.bit_pos() % 8) % 8;
                if reader.get(pad as u8)? != 0 {
                    return Err(invalid("nonzero bzip2 member padding"));
                }
                if let Refinement::SingleBlock(rounds) = refinement {
                    if blocks == 1 {
                        let block = match single_block {
                            Some(b) => b,
                            None => {
                                // Only reachable if a spurious BLOCK magic inside a 1-block member
                                // triggered the parallel path.
                                let mut r = Reader::with_position(input, 32 + 48);
                                Block::read(&mut r, 32, capacity)?
                            }
                        };
                        let mut writer = Writer::new(input[..4].to_vec());
                        block.refine(&mut writer, input, capacity, payload.len(), rounds)?;
                        candidate = Some(writer);
                    }
                }
                let consumed = reader.bit_pos() / 8;
                let candidate = candidate.and_then(|mut writer| {
                    footer(&mut writer, combined);
                    let (bytes, _) = writer.finish();
                    (bytes.len() < consumed).then_some(bytes)
                });
                return Ok(Member {
                    consumed,
                    payload,
                    blocks,
                    candidate,
                });
            }
            BLOCK => {}
            _ => return Err(invalid("invalid bzip2 block marker")),
        }
        let block = Block::read(&mut reader, block_start, capacity)?;
        combined = combined.rotate_left(1) ^ block.crc;
        match refinement {
            Refinement::AllBlocks(rounds) => {
                let start = payload.len();
                block.inflate(capacity, &mut payload, limit)?;
                block.refine(
                    candidate.as_mut().unwrap(),
                    input,
                    capacity,
                    payload.len() - start,
                    rounds,
                )?;
            }
            Refinement::SingleBlock(_) if blocks == 0 => {
                block.inflate(capacity, &mut payload, limit)?;
                single_block = Some(block);
            }
            _ => {
                single_block = None;
                block.inflate(capacity, &mut payload, limit)?;
            }
        }
        blocks += 1;
    }
}

fn apply_patch(
    writer: &mut Writer,
    input: &[u8],
    start: usize,
    end: usize,
    patch: Patch,
) -> io::Result<()> {
    match patch {
        Patch::Original => writer.copy(input, start, end),
        Patch::Rewritten {
            prefix_end,
            encoded,
            bits,
        } => {
            writer.copy(input, start, prefix_end)?;
            writer.copy(&encoded, 0, bits)
        }
    }
}

struct Block {
    crc: u32,
    start: usize,
    end: usize,
    prefix_end: usize,
    row: usize,
    alphabet: Vec<u8>,
    coding: entropy::Coding,
}

impl Block {
    fn read(reader: &mut Reader<'_>, start: usize, capacity: usize) -> io::Result<Self> {
        let crc = reader.get(32)? as u32;
        if reader.get(1)? != 0 {
            return Err(invalid("unsupported randomized bzip2 block"));
        }
        let row = reader.get(24)? as usize;
        let alphabet = read_alphabet(reader)?;
        let prefix_end = reader.bit_pos();
        let coding = entropy::read(reader, alphabet.len() + 2, capacity)?;
        Ok(Self {
            crc,
            start,
            end: reader.bit_pos(),
            prefix_end,
            row,
            alphabet,
            coding,
        })
    }

    fn inflate(&self, capacity: usize, output: &mut Vec<u8>, limit: usize) -> io::Result<()> {
        self.inflate_with_budget(capacity, output, limit, None)
    }

    fn inflate_with_budget(
        &self,
        capacity: usize,
        output: &mut Vec<u8>,
        limit: usize,
        shared_budget: Option<&transform::SharedBudget>,
    ) -> io::Result<()> {
        let start = output.len();
        self.decode_with_budget(capacity, output, limit, shared_budget)?;
        if crc32(&output[start..]) != self.crc {
            return Err(invalid("bzip2 block CRC mismatch"));
        }
        Ok(())
    }

    fn decode(&self, capacity: usize, output: &mut Vec<u8>, limit: usize) -> io::Result<()> {
        self.decode_with_budget(capacity, output, limit, None)
    }

    fn decode_with_budget(
        &self,
        capacity: usize,
        output: &mut Vec<u8>,
        limit: usize,
        shared_budget: Option<&transform::SharedBudget>,
    ) -> io::Result<()> {
        let (last, counts) = transform::from_tokens(&self.coding.tokens, &self.alphabet, capacity)?;
        transform::invert_with_budget(&last, counts, self.row, output, limit, shared_budget)
    }

    fn refine_patch(&self, capacity: usize, decoded: usize, rounds: usize) -> io::Result<Patch> {
        let block_bits = self.end - self.start;
        if block_bits >= 512 && block_bits.div_ceil(8) * 100 < decoded * 97 {
            let plan = entropy::optimize(
                &self.coding.tokens,
                self.alphabet.len() + 2,
                Some(&self.coding.tables),
                rounds,
            );
            if plan.bits < self.end - self.prefix_end {
                let (encoded, bits) = verified_entropy(&plan, self, capacity)?;
                return Ok(Patch::Rewritten {
                    prefix_end: self.prefix_end,
                    encoded,
                    bits,
                });
            }
        }
        Ok(Patch::Original)
    }

    fn refine(
        &self,
        writer: &mut Writer,
        input: &[u8],
        capacity: usize,
        decoded: usize,
        rounds: usize,
    ) -> io::Result<()> {
        let patch = self.refine_patch(capacity, decoded, rounds)?;
        apply_patch(writer, input, self.start, self.end, patch)
    }
}

fn verified_entropy(
    plan: &entropy::Plan,
    block: &Block,
    capacity: usize,
) -> io::Result<(Vec<u8>, usize)> {
    let mut writer = Writer::new(Vec::new());
    plan.write(&block.coding.tokens, &mut writer);
    let (mut bytes, bits) = writer.finish();
    // Provide the same look-ahead at the block boundary as a member footer.
    bytes.extend_from_slice(&[0; 3]);
    let mut reader = Reader::new(&bytes);
    let checked = entropy::read(&mut reader, block.alphabet.len() + 2, capacity)?;
    if checked.tokens != block.coding.tokens || reader.bit_pos() != bits || plan.bits != bits {
        return Err(invalid("bzip2 Huffman rewrite changed the block tokens"));
    }
    Ok((bytes, bits))
}

pub(super) fn level(input: &[u8]) -> io::Result<u8> {
    match input {
        [b'B', b'Z', b'h', digit @ b'1'..=b'9', ..] => Ok(*digit - b'0'),
        _ => Err(invalid("invalid bzip2 member header or trailing bytes")),
    }
}

pub(super) fn encode(input: &[u8], level: u8, rounds: usize) -> io::Result<Vec<u8>> {
    let capacity = usize::from(level) * 100_000;
    let blocks = transform::split_blocks(input, capacity);
    let mut writer = Writer::new(vec![b'B', b'Z', b'h', b'0' + level]);
    let mut combined = 0u32;
    if !blocks.is_empty() {
        let encoded: io::Result<Vec<_>> = if blocks.len() == 1 {
            vec![encode_block(blocks[0], capacity, rounds)]
                .into_iter()
                .collect()
        } else {
            blocks
                .par_iter()
                .map(|block| encode_block(block, capacity, rounds))
                .collect()
        };
        for (bytes, bits, crc) in encoded? {
            writer.copy(&bytes, 0, bits)?;
            combined = combined.rotate_left(1) ^ crc;
        }
    }
    footer(&mut writer, combined);
    Ok(writer.finish().0)
}

fn encode_block(input: &[u8], capacity: usize, rounds: usize) -> io::Result<(Vec<u8>, usize, u32)> {
    let crc = crc32(input);
    let (last, row) = transform::bwt(&transform::rle(input));
    let alphabet = transform::alphabet(&last);
    let tokens = transform::to_tokens(&last, &alphabet);
    let plan = entropy::optimize(&tokens, alphabet.len() + 2, None, rounds);
    let mut writer = Writer::new(Vec::with_capacity(plan.bits / 8 + 64));
    writer.put(BLOCK, 48);
    writer.put(u64::from(crc), 32);
    writer.put(0, 1);
    writer.put(row as u64, 24);
    write_alphabet(&alphabet, &mut writer);
    plan.write(&tokens, &mut writer);
    let (mut bytes, bits) = writer.finish();
    bytes.extend_from_slice(&[0; 3]);
    let mut reader = Reader::new(&bytes);
    let mut decoded = Vec::with_capacity(input.len());
    if reader.get(48)? != BLOCK {
        return Err(invalid("native bzip2 block has an invalid marker"));
    }
    let block = Block::read(&mut reader, 0, capacity)?;
    block.decode(capacity, &mut decoded, input.len())?;
    if block.crc != crc || reader.bit_pos() != bits || decoded != input {
        return Err(invalid("native bzip2 block did not round-trip"));
    }
    Ok((bytes, bits, crc))
}

fn read_alphabet(bits: &mut Reader<'_>) -> io::Result<Vec<u8>> {
    let groups = bits.get(16)?;
    let mut alphabet = Vec::new();
    for group in 0..16 {
        if groups & (0x8000 >> group) != 0 {
            let symbols = bits.get(16)?;
            for bit in 0..16 {
                if symbols & (0x8000 >> bit) != 0 {
                    alphabet.push(16 * group + bit);
                }
            }
        }
    }
    if alphabet.is_empty() {
        return Err(invalid("empty bzip2 symbol map"));
    }
    Ok(alphabet)
}

fn write_alphabet(alphabet: &[u8], writer: &mut Writer) {
    let mut groups = 0u64;
    let mut symbols = [0u64; 16];
    for &byte in alphabet {
        let group = usize::from(byte >> 4);
        groups |= 0x8000 >> group;
        symbols[group] |= 0x8000 >> (byte & 15);
    }
    writer.put(groups, 16);
    for mask in symbols.into_iter().filter(|&mask| mask != 0) {
        writer.put(mask, 16);
    }
}

fn footer(writer: &mut Writer, crc: u32) {
    writer.put(END, 48);
    writer.put(u64::from(crc), 32);
}

const fn crc_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0; 256]; 8];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = (byte as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1)
                ^ if crc & 0x8000_0000 != 0 {
                    0x04c1_1db7
                } else {
                    0
                };
            bit += 1;
        }
        tables[0][byte] = crc;
        byte += 1;
    }
    let mut slice = 1;
    while slice < tables.len() {
        byte = 0;
        while byte < 256 {
            let crc = tables[slice - 1][byte];
            tables[slice][byte] = (crc << 8) ^ tables[0][(crc >> 24) as usize];
            byte += 1;
        }
        slice += 1;
    }
    tables
}

fn crc32(bytes: &[u8]) -> u32 {
    const TABLES: [[u32; 256]; 8] = crc_tables();
    let mut crc = u32::MAX;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let [a, b, c, d] = (crc ^ u32::from_be_bytes(chunk[..4].try_into().unwrap())).to_be_bytes();
        crc = TABLES[7][usize::from(a)]
            ^ TABLES[6][usize::from(b)]
            ^ TABLES[5][usize::from(c)]
            ^ TABLES[4][usize::from(d)]
            ^ TABLES[3][usize::from(chunk[4])]
            ^ TABLES[2][usize::from(chunk[5])]
            ^ TABLES[1][usize::from(chunk[6])]
            ^ TABLES[0][usize::from(chunk[7])];
    }
    for &byte in chunks.remainder() {
        crc = (crc << 8) ^ TABLES[0][usize::from((crc >> 24) as u8 ^ byte)];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{recompress, Effort};
    use std::io::Write as _;

    #[test]
    fn crc_matches_bzip2_check_value() {
        assert_eq!(crc32(b"123456789"), 0xfc89_1918);
        let long: Vec<u8> = (0..1024).map(|i| (i * 37 + 13) as u8).collect();
        // Verify slice-by-8 against simple byte-by-byte reference
        const TABLES: [[u32; 256]; 8] = crc_tables();
        let mut expected = u32::MAX;
        for &b in &long {
            expected = (expected << 8) ^ TABLES[0][usize::from((expected >> 24) as u8 ^ b)];
        }
        assert_eq!(crc32(&long), !expected);
    }

    #[test]
    fn multiblock_encode_decode_and_recompress_roundtrip() {
        // Generate ~450 KiB of structured compressible data (5 blocks at level 1, 1 block at level 9).
        let mut data = Vec::with_capacity(450_000);
        for i in 0..15_000u32 {
            data.extend_from_slice(
                format!("record-{:05}: the quick brown fox jumps over {}\n", i, i % 97).as_bytes(),
            );
        }
        let bz1 = encode(&data, 1, 4).unwrap();
        let decoded = read(&bz1, data.len() + 1024, Refinement::None).unwrap();
        assert_eq!(decoded.payload, data);
        assert!(decoded.blocks >= 4);

        // Recompress level-1 multi-block to level-9 (Smart & Fast)
        let smart = recompress(&bz1, Effort::Smart).unwrap().unwrap();
        assert!(smart.bytes.len() < bz1.len());
        let verified = read(&smart.bytes, data.len() + 1024, Refinement::None).unwrap();
        assert_eq!(verified.payload, data);

        // Multi-block level-1 with AllBlocks refinement directly
        let refined = read(&bz1, data.len() + 1024, Refinement::AllBlocks(3)).unwrap();
        assert_eq!(refined.payload, data);
        if let Some(cand) = refined.candidate {
            let v = read(&cand, data.len() + 1024, Refinement::None).unwrap();
            assert_eq!(v.payload, data);
        }

        // Multi-block level-2 (200KB blocks) with AllBlocks refinement (tests level > 1 parallel decode!)
        let bz2 = encode(&data, 2, 2).unwrap();
        let d2 = read(&bz2, data.len() + 1024, Refinement::AllBlocks(3)).unwrap();
        assert_eq!(d2.payload, data);
        assert!(d2.blocks >= 2);
        if let Some(cand) = d2.candidate {
            let v = read(&cand, data.len() + 1024, Refinement::None).unwrap();
            assert_eq!(v.payload, data);
        }
    }

    #[test]
    fn parallel_blocks_decode_at_the_exact_size_limit() {
        let mut data = Vec::new();
        for i in 0..5_000 {
            writeln!(data, "record={i:05} region={} status=completed", i % 97).unwrap();
        }
        data.truncate(196_000);
        let compressed = encode(&data, 1, 2).unwrap();
        assert!(compressed.len() >= 1024);
        assert_eq!(scan_block_starts(&compressed).len(), 2);

        for workers in [2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                for _ in 0..16 {
                    let decoded = read(&compressed, data.len(), Refinement::None).unwrap();
                    assert_eq!(decoded.blocks, 2);
                    assert_eq!(decoded.payload, data);
                }
                let err = read(&compressed, data.len() - 1, Refinement::None)
                    .err()
                    .expect("must enforce the decoded size limit");
                assert!(err.to_string().contains("decoded bytes exceed"), "{err}");
            });
        }
    }
}
