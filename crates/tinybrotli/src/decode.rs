//! Decoding ordinary Brotli streams with bounded output.

use super::{
    bits::Reader,
    dictionary,
    format::{self, BLOCK_BASE, BLOCK_BITS},
    invalid,
    prefix::Tree,
};
use std::io;

const CONTEXTS: &[u8; 768] = include_bytes!("contexts.bin");

#[inline(always)]
pub(super) fn context(mode: u8, previous: u8, earlier: u8) -> usize {
    let value = match mode {
        0 => previous & 63,
        1 => previous >> 2,
        2 => CONTEXTS[usize::from(previous)] | CONTEXTS[256 + usize::from(earlier)],
        3 => (CONTEXTS[512 + usize::from(previous)] << 3) | CONTEXTS[512 + usize::from(earlier)],
        _ => unreachable!(),
    };
    usize::from(value)
}

#[inline(always)]
pub(super) fn byte_before(data: &[u8], position: usize, distance: usize) -> u8 {
    if position >= distance {
        data[position - distance]
    } else {
        0
    }
}

pub(super) fn read(source: &[u8], limit: usize) -> io::Result<(Vec<u8>, u8)> {
    let mut output = Vec::new();
    let window_bits = decode(source, limit, &mut output)?;
    Ok((output, window_bits))
}

pub(super) fn verify(source: &[u8], expected: &[u8], window: u8) -> io::Result<()> {
    let mut output = Verify {
        expected,
        written: 0,
    };
    let output_window = decode(source, expected.len(), &mut output)?;
    if output_window > window || output.written != expected.len() {
        return Err(invalid("recompressed Brotli failed lossless verification"));
    }
    Ok(())
}

fn decode(source: &[u8], limit: usize, output: &mut impl Output) -> io::Result<u8> {
    let mut bits = Reader::new(source);
    let window_bits = format::read_window(&mut bits)?;
    let window = (1 << window_bits) - 16;
    let mut recent = format::LAST_DISTANCES;
    loop {
        let is_last = bits.take(1)? != 0;
        if is_last && bits.take(1)? != 0 {
            break;
        }
        let size = format::meta_length(&mut bits)?;
        let end = output.decoded().len() + size;
        if end > limit {
            return Err(invalid("decoded Brotli payload exceeds the preset limit"));
        }
        output.reserve(end, limit)?;
        if !is_last && bits.take(1)? != 0 {
            output.append(bits.aligned_bytes(size)?)?;
        } else {
            read_compressed(&mut bits, output, end, window, &mut recent)?;
        }
        if is_last {
            break;
        }
    }
    bits.finish()?;
    Ok(window_bits)
}

struct BlockStream {
    count: usize,
    state: Option<BlockState>,
}

struct BlockState {
    types: Tree,
    lengths: Tree,
    current: usize,
    previous: usize,
    remaining: usize,
}

impl BlockStream {
    fn read(bits: &mut Reader<'_>) -> io::Result<Self> {
        let count = format::read_count(bits)?;
        let state = if count == 1 {
            None
        } else {
            let types = Tree::read(bits, count + 2)?;
            let lengths = Tree::read(bits, BLOCK_BITS.len())?;
            let remaining = block_count(&lengths, bits)?;
            Some(BlockState {
                types,
                lengths,
                current: 0,
                previous: 1,
                remaining,
            })
        };
        Ok(Self { count, state })
    }

    #[inline]
    fn next(&mut self, bits: &mut Reader<'_>) -> io::Result<usize> {
        let Some(state) = &mut self.state else {
            return Ok(0);
        };
        if state.remaining == 0 {
            let symbol = state.types.take(bits)?;
            let next = match symbol {
                0 => state.previous,
                1 if state.current + 1 == self.count => 0,
                1 => state.current + 1,
                _ => symbol - 2,
            };
            state.previous = state.current;
            state.current = next;
            state.remaining = block_count(&state.lengths, bits)?;
        }
        state.remaining -= 1;
        Ok(state.current)
    }
}

fn block_count(tree: &Tree, bits: &mut Reader<'_>) -> io::Result<usize> {
    let symbol = tree.take(bits)?;
    Ok(BLOCK_BASE[symbol] + bits.take(BLOCK_BITS[symbol])? as usize)
}

struct ContextMap {
    count: usize,
    indexes: Vec<u8>,
}

impl ContextMap {
    fn read(bits: &mut Reader<'_>, size: usize) -> io::Result<Self> {
        let count = format::read_count(bits)?;
        if count == 1 {
            return Ok(Self {
                count,
                indexes: Vec::new(),
            });
        }
        let max_run = if bits.take(1)? == 0 {
            0
        } else {
            bits.take(4)? as usize + 1
        };
        let tree = Tree::read(bits, count + max_run)?;
        let mut indexes = Vec::with_capacity(size);
        while indexes.len() < size {
            let symbol = tree.take(bits)?;
            if (1..=max_run).contains(&symbol) {
                let run = (1 << symbol) + bits.take(symbol as u8)? as usize;
                if run > size - indexes.len() {
                    return Err(invalid("Brotli context map run exceeds its size"));
                }
                indexes.resize(indexes.len() + run, 0);
            } else {
                indexes.push(symbol.saturating_sub(max_run) as u8);
            }
        }
        if bits.take(1)? != 0 {
            let mut front: [u8; 256] = std::array::from_fn(|index| index as u8);
            for item in &mut indexes {
                let index = usize::from(*item);
                *item = front[index];
                front[..=index].rotate_right(1);
            }
        }
        let mut seen = [false; 256];
        for &index in &indexes {
            seen[usize::from(index)] = true;
        }
        if seen[..count].contains(&false) {
            return Err(invalid("Brotli context map omits a declared prefix tree"));
        }
        Ok(Self { count, indexes })
    }

    #[inline]
    fn get(&self, index: usize) -> usize {
        if self.count == 1 {
            0
        } else {
            usize::from(self.indexes[index])
        }
    }
}

fn read_trees(bits: &mut Reader<'_>, count: usize, alphabet: usize) -> io::Result<Vec<Tree>> {
    (0..count).map(|_| Tree::read(bits, alphabet)).collect()
}

fn read_compressed(
    bits: &mut Reader<'_>,
    output: &mut impl Output,
    end: usize,
    window: usize,
    recent: &mut [usize; 4],
) -> io::Result<()> {
    let mut literals = BlockStream::read(bits)?;
    let mut commands = BlockStream::read(bits)?;
    let mut distances = BlockStream::read(bits)?;
    let postfix = bits.take(2)? as u8;
    let direct = (bits.take(4)? as usize) << postfix;
    let modes: Vec<u8> = (0..literals.count)
        .map(|_| bits.take(2).map(|value| value as u8))
        .collect::<io::Result<_>>()?;
    let literal_map = ContextMap::read(bits, literals.count * 64)?;
    let distance_map = ContextMap::read(bits, distances.count * 4)?;
    let literal_trees = read_trees(bits, literal_map.count, 256)?;
    let command_trees = read_trees(bits, commands.count, 704)?;
    let distance_trees = read_trees(bits, distance_map.count, 16 + direct + (48 << postfix))?;

    let mut dictionary_bytes = [0; 37];
    let simple_lit = literals.state.is_none();
    let simple_cmd = commands.state.is_none();
    let simple_dist = distances.state.is_none();
    while output.decoded().len() < end {
        let at = output.decoded().len();
        let bit_at = bits.position();
        let cmd_block = if simple_cmd { 0 } else { commands.next(bits)? };
        let command = command_trees[cmd_block].take(bits)?;
        let (insert, length) = format::lengths(bits, command)?;
        if insert > end - at {
            return Err(invalid("Brotli literals exceed the meta-block length"));
        }
        if insert != 0 {
            if simple_lit {
                if literal_map.count == 1 {
                    let tree = &literal_trees[0];
                    for _ in 0..insert {
                        output.literal(tree.take(bits)? as u8)?;
                    }
                } else {
                    let mode = modes[0];
                    let map = &literal_map.indexes[..64];
                    let decoded = output.decoded();
                    let pos = decoded.len();
                    let mut prev = byte_before(decoded, pos, 1);
                    let mut earlier = byte_before(decoded, pos, 2);
                    for _ in 0..insert {
                        let id = context(mode, prev, earlier);
                        let byte = literal_trees[usize::from(map[id])].take(bits)? as u8;
                        output.literal(byte)?;
                        earlier = prev;
                        prev = byte;
                    }
                }
            } else {
                for _ in 0..insert {
                    let block = literals.next(bits)?;
                    let tree = if literal_map.count == 1 {
                        0
                    } else {
                        let pos = output.decoded().len();
                        let id = context(
                            modes[block],
                            byte_before(output.decoded(), pos, 1),
                            byte_before(output.decoded(), pos, 2),
                        );
                        literal_map.get(block * 64 + id)
                    };
                    output.literal(literal_trees[tree].take(bits)? as u8)?;
                }
            }
        }
        if output.decoded().len() == end {
            break;
        }
        let offset = if command < 128 {
            0
        } else {
            let block = if simple_dist { 0 } else { distances.next(bits)? };
            let tree = distance_map.get(block * 4 + format::distance_context(length));
            distance_trees[tree].take(bits)?
        };
        let distance = format::distance(bits, offset, recent, postfix, direct)?;
        let max_distance = window.min(output.decoded().len());
        if distance > max_distance {
            let size =
                dictionary::word(length, distance - max_distance - 1, &mut dictionary_bytes)?;
            if size > end - output.decoded().len() {
                return Err(invalid(
                    "Brotli dictionary copy exceeds the meta-block length",
                ));
            }
            output.append(&dictionary_bytes[..size])?;
        } else {
            if length > end - output.decoded().len() {
                return Err(invalid("Brotli history copy exceeds the meta-block length"));
            }
            output.copy_match(distance, length)?;
            if offset != 0 {
                format::push_distance(recent, distance);
            }
        }
        if output.decoded().len() == at && bits.position() == bit_at {
            return Err(invalid("Brotli command did not advance the stream"));
        }
    }
    Ok(())
}

trait Output {
    fn decoded(&self) -> &[u8];
    fn reserve(&mut self, end: usize, limit: usize) -> io::Result<()>;
    fn append(&mut self, data: &[u8]) -> io::Result<()>;
    fn literal(&mut self, byte: u8) -> io::Result<()>;
    fn copy_match(&mut self, distance: usize, count: usize) -> io::Result<()>;
}

impl Output for Vec<u8> {
    #[inline(always)]
    fn decoded(&self) -> &[u8] {
        self
    }

    fn reserve(&mut self, end: usize, limit: usize) -> io::Result<()> {
        if end > self.capacity() {
            let capacity = end.max(self.capacity().saturating_mul(2)).min(limit);
            self.try_reserve_exact(capacity - self.len())
                .map_err(io::Error::other)?;
        }
        Ok(())
    }

    #[inline(always)]
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.extend_from_slice(data);
        Ok(())
    }

    #[inline(always)]
    fn literal(&mut self, byte: u8) -> io::Result<()> {
        self.push(byte);
        Ok(())
    }

    #[inline(always)]
    fn copy_match(&mut self, distance: usize, count: usize) -> io::Result<()> {
        copy_bytes(self, distance, count);
        Ok(())
    }
}

struct Verify<'a> {
    expected: &'a [u8],
    written: usize,
}

impl Output for Verify<'_> {
    #[inline(always)]
    fn decoded(&self) -> &[u8] {
        &self.expected[..self.written]
    }

    fn reserve(&mut self, _end: usize, _limit: usize) -> io::Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let end = self.written + data.len();
        if self.expected.get(self.written..end) != Some(data) {
            return Err(invalid("recompressed Brotli payload differs"));
        }
        self.written = end;
        Ok(())
    }

    #[inline(always)]
    fn literal(&mut self, byte: u8) -> io::Result<()> {
        if self.expected.get(self.written) != Some(&byte) {
            return Err(invalid("recompressed Brotli payload differs"));
        }
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    fn copy_match(&mut self, distance: usize, count: usize) -> io::Result<()> {
        // The prefix has already been verified. Checking these spans also checks
        // overlapping copies because each copied byte refers to an earlier byte.
        let start = self.written - distance;
        let end = self.written + count;
        if self.expected[start..start + count] != self.expected[self.written..end] {
            return Err(invalid("recompressed Brotli payload differs"));
        }
        self.written = end;
        Ok(())
    }
}

#[inline(always)]
fn copy_bytes(output: &mut Vec<u8>, distance: usize, count: usize) {
    let start = output.len() - distance;
    if distance >= count {
        output.extend_from_within(start..start + count);
        return;
    }
    if distance == 1 {
        output.resize(output.len() + count, output[start]);
        return;
    }
    let mut remaining = count;
    let mut available = distance;
    while remaining != 0 {
        let chunk = available.min(remaining);
        output.extend_from_within(start..start + chunk);
        available += chunk;
        remaining -= chunk;
    }
}
