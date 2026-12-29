//! Rewrite only the VP8 keyframe entropy coding.

use super::entropy::{Probabilities, Rate, Writer, COEFF_SIZE};
use crate::{
    riff,
    vp8::{
        read, read_macroblock, read_partitions, BoolReader, Context, Header, HeaderPhase,
        ReadFlags, COEFF_DEFAULT, COEFF_UPDATE,
    },
    MAX_PIXELS,
};

struct HeaderTrace<'a> {
    reader: BoolReader<'a>,
    events: Vec<(u8, bool)>,
    phases: [usize; 3],
}

impl ReadFlags for HeaderTrace<'_> {
    fn flag(&mut self, probability: u8) -> bool {
        let value = self.reader.flag(probability);
        self.events.push((probability, value));
        value
    }

    fn valid(&self) -> bool {
        self.reader.valid()
    }

    fn header_phase(&mut self, phase: HeaderPhase) {
        self.phases[phase as usize] = self.events.len();
    }
}

impl HeaderTrace<'_> {
    fn encode(&self, probabilities: &Probabilities) -> Vec<u8> {
        let [partitions, coefficients, skip] = self.phases;
        let mut writer = Writer::new();
        for &(probability, value) in &self.events[..partitions] {
            writer.bit(probability, value);
        }
        writer.value(0, 2); // A single coefficient partition.
        for &(p, bit) in &self.events[partitions + 2..coefficients] {
            writer.bit(p, bit);
        }
        for (i, &p) in probabilities.iter().enumerate() {
            let update = p != COEFF_DEFAULT[i];
            writer.bit(COEFF_UPDATE[i], update);
            if update {
                writer.value(u32::from(p), 8);
            }
        }
        for &(p, bit) in &self.events[skip..] {
            writer.bit(p, bit);
        }
        writer.finish()
    }
}

#[derive(Clone, Copy)]
enum Symbol {
    Probability(u8),
    Coefficient(usize),
}

struct TokenReader<'a, 'data, F> {
    reader: &'a mut BoolReader<'data>,
    emit: &'a mut F,
}

impl<F: FnMut(Symbol, bool)> ReadFlags for TokenReader<'_, '_, F> {
    fn flag(&mut self, probability: u8) -> bool {
        let value = self.reader.flag(probability);
        (self.emit)(Symbol::Probability(probability), value);
        value
    }

    fn valid(&self) -> bool {
        self.reader.valid()
    }

    fn coefficient(&mut self, probability: u8, index: usize) -> bool {
        let value = self.reader.flag(probability);
        (self.emit)(Symbol::Coefficient(index), value);
        value
    }
}

fn scan(
    header: &Header,
    flags: &mut impl ReadFlags,
    tokens: &[u8],
    cols: usize,
    rows: usize,
    mut emit: impl FnMut(Symbol, bool),
) -> Option<()> {
    let mut partitions = read_partitions(tokens, header.partitions)?;
    let mut top: Vec<_> = (0..cols).map(|_| Context::default()).collect();
    for row in 0..rows {
        let mut source = TokenReader {
            reader: &mut partitions[row % header.partitions],
            emit: &mut emit,
        };
        let mut left = Context::default();
        for top in &mut top {
            let mb = header.block(flags, top, &mut left);
            read_macroblock(&mb, &mut source, header, top, &mut left, &mut [[0; 16]; 24]);
            if !flags.valid() || !source.valid() {
                return None;
            }
        }
    }
    Some(())
}

pub(crate) fn recompress(source: &[u8]) -> Option<Vec<u8>> {
    let (width, height) = riff::vp8_dimensions(source)?;
    let tag = riff::read_u24(*source.first_chunk()?) as u32;
    if width * height > MAX_PIXELS || tag & 0x10 == 0 || (tag >> 1) & 7 > 3 {
        return None;
    }
    let (first, tokens) = source[10..].split_at_checked((tag >> 5) as usize)?;
    let mut trace = HeaderTrace {
        reader: BoolReader::new(first),
        events: Vec::new(),
        phases: [0; 3],
    };
    let header = Header::read(&mut trace)?;
    let cols = width.div_ceil(16);
    let rows = height.div_ceil(16);
    let mut counts = [[0; 2]; COEFF_SIZE];
    scan(&header, &mut trace, tokens, cols, rows, |symbol, bit| {
        if let Symbol::Coefficient(i) = symbol {
            counts[i][usize::from(bit)] += 1;
        }
    })?;

    let trained = Rate::new().train(&counts, &COEFF_DEFAULT);
    let tables = [trained, header.coeff];
    let mut streams: [Writer; 2] = std::array::from_fn(|_| Writer::new());
    let mut flags = BoolReader::new(first);
    Header::read(&mut flags)?;
    scan(&header, &mut flags, tokens, cols, rows, |symbol, bit| {
        for (table, writer) in tables.iter().zip(&mut streams) {
            let probability = match symbol {
                Symbol::Probability(p) => p,
                Symbol::Coefficient(i) => table[i],
            };
            writer.bit(probability, bit);
        }
    })?;
    let mut best: Option<Vec<u8>> = None;
    for (table, stream) in tables.iter().zip(streams) {
        let flags = trace.encode(table);
        if flags.len() >= 1 << 19 {
            continue;
        }
        let stream = stream.finish();
        let size = 10 + flags.len() + stream.len();
        if size.div_ceil(2) >= source.len().div_ceil(2)
            || best.as_ref().is_some_and(|prior| size >= prior.len())
        {
            continue;
        }
        let tag = ((flags.len() as u32) << 5) | (tag & 31);
        let mut output = Vec::with_capacity(size);
        output.extend_from_slice(&tag.to_le_bytes()[..3]);
        output.extend_from_slice(&source[3..10]);
        output.extend(flags);
        output.extend(stream);
        best = Some(output);
    }
    let output = best?;
    let original = read(source)?;
    let decoded = read(&output)?;
    (original.y.pixels == decoded.y.pixels
        && original.u.pixels == decoded.u.pixels
        && original.v.pixels == decoded.v.pixels)
        .then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_vp8_entropy_padding_without_changing_the_picture() {
        let input = include_bytes!("../../../tests/fixtures/webp/odd-vp8-alpha.webp");
        let mut body = riff::body(input).unwrap();
        let vp8 = std::iter::from_fn(|| riff::Chunk::take(&mut body))
            .find(|chunk| chunk.tag == *b"VP8 ")
            .unwrap();
        let mut padded = vp8.payload.to_vec();
        padded.resize(padded.len() + 64, 0);
        let result = recompress(&padded).unwrap();
        assert!(result.len() < padded.len());
        assert_eq!(
            read(&result).unwrap().rgba(None),
            read(vp8.payload).unwrap().rgba(None)
        );
        assert!(recompress(&vp8.payload[..10]).is_none());
    }
}
