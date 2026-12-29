use super::bits::ReverseBits;
use super::{fse, invalid};
use std::io;

const MAX_WEIGHT: usize = 11;

#[derive(Clone, Copy, Default)]
struct Code {
    symbol: u8,
    bits: u8,
}

struct Huffman {
    log: u8,
    codes: Box<[Code]>,
}

impl Huffman {
    fn read(data: &[u8]) -> io::Result<(Self, &[u8])> {
        let (&header, data) = data
            .split_first()
            .ok_or_else(|| invalid("missing Huffman weights header"))?;
        let (mut weights, rest) = if header >= 128 {
            let count = usize::from(header) - 127;
            let (packed, rest) = data
                .split_at_checked(count.div_ceil(2))
                .ok_or_else(|| invalid("truncated direct Huffman weights"))?;
            let weights = packed
                .iter()
                .flat_map(|&pair| [pair >> 4, pair & 15])
                .take(count)
                .collect();
            (weights, rest)
        } else {
            let (packed, rest) = data
                .split_at_checked(usize::from(header))
                .ok_or_else(|| invalid("truncated FSE Huffman weights"))?;
            let (model, header_size) = fse::Table::read(packed, 6, MAX_WEIGHT)?;
            let weights = model.read_weights(&mut ReverseBits::new(&packed[header_size..])?)?;
            (weights, rest)
        };

        let mut counts = [0usize; MAX_WEIGHT + 1];
        for &weight in &weights {
            let count = counts
                .get_mut(usize::from(weight))
                .ok_or_else(|| invalid("Huffman weight exceeds its maximum"))?;
            *count += 1;
        }
        let used = counts[1..]
            .iter()
            .enumerate()
            .map(|(weight, count)| count << weight)
            .sum::<usize>();
        if used == 0 || used >= 1 << MAX_WEIGHT {
            return Err(invalid("invalid Huffman weight total"));
        }
        let log = used.ilog2() + 1;
        let size = 1 << log;
        let last = size - used;
        if !last.is_power_of_two() {
            return Err(invalid("invalid implicit Huffman weight"));
        }
        let last_weight = (last.ilog2() + 1) as usize;
        weights.push(last_weight as u8);
        counts[last_weight] += 1;
        if counts[1] < 2 || counts[1] % 2 != 0 {
            return Err(invalid("invalid least-weight Huffman rank"));
        }

        let mut rank = [0; MAX_WEIGHT + 1];
        for weight in 2..rank.len() {
            rank[weight] = rank[weight - 1] + (counts[weight - 1] << (weight - 2));
        }
        let mut codes = vec![Code::default(); size].into_boxed_slice();
        for (symbol, weight) in weights.into_iter().enumerate() {
            let weight = usize::from(weight);
            if weight != 0 {
                let start = rank[weight];
                let end = start + (1 << (weight - 1));
                codes[start..end].fill(Code {
                    symbol: symbol as u8,
                    bits: log as u8 + 1 - weight as u8,
                });
                rank[weight] = end;
            }
        }
        Ok((
            Self {
                log: log as u8,
                codes,
            },
            rest,
        ))
    }

    #[inline(always)]
    fn decode_one_fast(&self, stream: &mut ReverseBits<'_>, log: u8, mask: usize) -> u8 {
        let idx = ((stream.word >> (stream.buffered - log)) as usize) & mask;
        let code = self.codes[idx];
        stream.buffered -= code.bits;
        code.symbol
    }

    fn decode_tail(&self, stream: &mut ReverseBits<'_>, output: &mut [u8]) -> io::Result<()> {
        let log = self.log;
        let mask = (1usize << log) - 1;
        for byte in output {
            stream.refill_fast();
            if stream.buffered >= log {
                *byte = self.decode_one_fast(stream, log, mask);
            } else {
                let code = self.codes[stream.lookahead(log)];
                stream.skip_buffered(code.bits)?;
                *byte = code.symbol;
            }
        }
        if stream.remaining() != 0 {
            return Err(invalid("unused Huffman bits"));
        }
        Ok(())
    }

    fn decode(&self, data: &[u8], output: &mut [u8]) -> io::Result<()> {
        let mut stream = ReverseBits::new(data)?;
        let log = self.log;
        let mask = (1usize << log) - 1;
        let mut pos = 0usize;
        while pos + 2 <= output.len() && stream.unread.len() >= 4 {
            stream.refill_fast();
            output[pos] = self.decode_one_fast(&mut stream, log, mask);
            output[pos + 1] = self.decode_one_fast(&mut stream, log, mask);
            pos += 2;
        }
        self.decode_tail(&mut stream, &mut output[pos..])
    }

    fn decode_four(&self, data: &[u8], output: &mut [u8]) -> io::Result<()> {
        let (sizes, data) = data
            .split_first_chunk::<6>()
            .ok_or_else(|| invalid("truncated Huffman jump table"))?;
        let chunk = output.len().div_ceil(4);
        let (s0, rest) = output
            .split_at_mut_checked(chunk)
            .ok_or_else(|| invalid("invalid decoded sizes of the four Huffman streams"))?;
        let (s1, rest) = rest
            .split_at_mut_checked(chunk)
            .ok_or_else(|| invalid("invalid decoded sizes of the four Huffman streams"))?;
        let (s2, s3) = rest
            .split_at_mut_checked(chunk)
            .ok_or_else(|| invalid("invalid decoded sizes of the four Huffman streams"))?;

        let n0 = usize::from(u16::from_le_bytes([sizes[0], sizes[1]]));
        let n1 = usize::from(u16::from_le_bytes([sizes[2], sizes[3]]));
        let n2 = usize::from(u16::from_le_bytes([sizes[4], sizes[5]]));
        let (d0, data) = data
            .split_at_checked(n0)
            .ok_or_else(|| invalid("Huffman jump table exceeds the literals section"))?;
        let (d1, data) = data
            .split_at_checked(n1)
            .ok_or_else(|| invalid("Huffman jump table exceeds the literals section"))?;
        let (d2, d3) = data
            .split_at_checked(n2)
            .ok_or_else(|| invalid("Huffman jump table exceeds the literals section"))?;

        let mut r0 = ReverseBits::new(d0)?;
        let mut r1 = ReverseBits::new(d1)?;
        let mut r2 = ReverseBits::new(d2)?;
        let mut r3 = ReverseBits::new(d3)?;

        // 4-way interleaved decode exposes instruction-level parallelism across all 4 streams.
        let log = self.log;
        let mask = (1usize << log) - 1;
        let min_len = s3.len();
        let mut i = 0usize;
        while i + 2 <= min_len
            && r0.unread.len() >= 4
            && r1.unread.len() >= 4
            && r2.unread.len() >= 4
            && r3.unread.len() >= 4
        {
            r0.refill_fast();
            r1.refill_fast();
            r2.refill_fast();
            r3.refill_fast();

            s0[i] = self.decode_one_fast(&mut r0, log, mask);
            s1[i] = self.decode_one_fast(&mut r1, log, mask);
            s2[i] = self.decode_one_fast(&mut r2, log, mask);
            s3[i] = self.decode_one_fast(&mut r3, log, mask);

            s0[i + 1] = self.decode_one_fast(&mut r0, log, mask);
            s1[i + 1] = self.decode_one_fast(&mut r1, log, mask);
            s2[i + 1] = self.decode_one_fast(&mut r2, log, mask);
            s3[i + 1] = self.decode_one_fast(&mut r3, log, mask);

            i += 2;
        }

        self.decode_tail(&mut r0, &mut s0[i..])?;
        self.decode_tail(&mut r1, &mut s1[i..])?;
        self.decode_tail(&mut r2, &mut s2[i..])?;
        self.decode_tail(&mut r3, &mut s3[i..])
    }
}

#[derive(Default)]
pub(super) struct Literals {
    table: Option<Huffman>,
    scratch: Vec<u8>,
}

impl Literals {
    pub(super) fn read<'a>(
        &'a mut self,
        data: &'a [u8],
        limit: usize,
    ) -> io::Result<(&'a [u8], &'a [u8])> {
        let &first = data
            .first()
            .ok_or_else(|| invalid("missing literals section"))?;
        let kind = first & 3;
        let format = (first >> 2) & 3;
        let (width, size_bits) = if kind < 2 {
            (
                match format {
                    1 => 2,
                    3 => 3,
                    _ => 1,
                },
                0,
            )
        } else {
            match format {
                0 | 1 => (3, 10),
                2 => (4, 14),
                _ => (5, 18),
            }
        };
        let (header, data) = data
            .split_at_checked(width)
            .ok_or_else(|| invalid("truncated literals header"))?;
        let mut word = [0; 8];
        word[..width].copy_from_slice(header);
        let word = u64::from_le_bytes(word);
        let regenerated = if width == 1 {
            usize::from(first >> 3)
        } else if kind < 2 {
            (word >> 4) as usize
        } else {
            ((word >> 4) & ((1 << size_bits) - 1)) as usize
        };
        if regenerated > limit {
            return Err(invalid("literals exceed the decoded block limit"));
        }
        let encoded = match kind {
            0 => regenerated,
            1 => 1,
            _ => (word >> (4 + size_bits)) as usize,
        };
        let (payload, remaining) = data
            .split_at_checked(encoded)
            .ok_or_else(|| invalid("truncated literals payload"))?;
        if kind == 0 {
            return Ok((payload, remaining));
        }

        self.scratch.clear();
        self.scratch
            .resize(regenerated, if kind == 1 { payload[0] } else { 0 });
        if kind >= 2 {
            let streams = if kind == 2 {
                let (table, streams) = Huffman::read(payload)?;
                self.table = Some(table);
                streams
            } else {
                payload
            };
            let table = self
                .table
                .as_ref()
                .ok_or_else(|| invalid("missing previous Huffman table"))?;
            if format == 0 {
                table.decode(streams, &mut self.scratch)?;
            } else {
                table.decode_four(streams, &mut self.scratch)?;
            }
        }
        Ok((&self.scratch, remaining))
    }
}
