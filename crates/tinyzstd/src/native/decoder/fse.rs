use super::bits::{ForwardBits, ReverseBits};
use super::invalid;
use std::io;

#[derive(Clone, Copy, Default)]
pub(super) struct State {
    pub(super) symbol: usize,
    bits: u8,
    base: usize,
}

impl State {
    #[inline(always)]
    pub(super) fn next(self, stream: &mut ReverseBits<'_>) -> io::Result<usize> {
        Ok(self.base + stream.take(self.bits)?)
    }
}

pub(super) struct Table {
    log: u8,
    states: Box<[State]>,
}

impl Table {
    pub(super) fn new(log: u8, counts: &[i16]) -> Self {
        let size = 1 << log;
        let mut next: Vec<_> = counts
            .iter()
            .map(|count| usize::from(count.unsigned_abs()))
            .collect();
        let states = super::super::fse::spread_symbols(log, counts)
            .into_iter()
            .map(|symbol| {
                let bits = log - next[symbol].ilog2() as u8;
                let base = (next[symbol] << bits) - size;
                next[symbol] += 1;
                State { symbol, bits, base }
            })
            .collect();
        Self { log, states }
    }

    pub(super) fn single(symbol: u8) -> Self {
        Self {
            log: 0,
            states: Box::new([State {
                symbol: usize::from(symbol),
                ..State::default()
            }]),
        }
    }

    pub(super) fn read(data: &[u8], max_log: u8, max_symbol: usize) -> io::Result<(Self, usize)> {
        let mut stream = ForwardBits::new(data);
        let log = stream.take(4)? as u8 + 5;
        if log > max_log {
            return Err(invalid("FSE table exceeds its maximum accuracy"));
        }
        let mut counts = [0; 53];
        let mut symbols = 0;
        let mut nonzero = 0;
        let mut remaining = 1usize << log;
        while remaining != 0 {
            if symbols > max_symbol {
                return Err(invalid("FSE distribution exceeds its symbol alphabet"));
            }
            let width = (remaining + 1).ilog2() as u8;
            let threshold = 1 << width;
            let short = 2 * threshold - 2 - remaining;
            let low = stream.take(width)?;
            let value = if low < short {
                low
            } else {
                let value = low | (stream.take(1)? << width);
                if value >= threshold {
                    value - short
                } else {
                    value
                }
            };
            let count = value as i16 - 1;
            counts[symbols] = count;
            symbols += 1;

            if count == 0 {
                loop {
                    let zeros = stream.take(2)?;
                    symbols += zeros;
                    if symbols > max_symbol {
                        return Err(invalid("FSE zero run exceeds its symbol alphabet"));
                    }
                    if zeros != 3 {
                        break;
                    }
                }
            } else {
                remaining = remaining
                    .checked_sub(usize::from(count.unsigned_abs()))
                    .ok_or_else(|| invalid("invalid FSE probability total"))?;
                nonzero += 1;
            }
        }
        if nonzero < 2 {
            return Err(invalid("FSE distribution requires two symbols"));
        }
        Ok((Self::new(log, &counts[..symbols]), stream.consumed()))
    }

    pub(super) fn start(&self, stream: &mut ReverseBits<'_>) -> io::Result<usize> {
        stream.take(self.log)
    }

    #[inline(always)]
    pub(super) fn state(&self, index: usize) -> State {
        self.states[index]
    }

    pub(super) fn read_weights(&self, stream: &mut ReverseBits<'_>) -> io::Result<Vec<u8>> {
        let mut states = [self.start(stream)?, self.start(stream)?];
        let mut weights = Vec::with_capacity(255);
        loop {
            let current = self.state(states[0]);
            weights.push(current.symbol as u8);
            if weights.len() >= 255 {
                return Err(invalid("too many explicit Huffman weights"));
            }
            if usize::from(current.bits) > stream.remaining() {
                weights.push(self.state(states[1]).symbol as u8);
                return Ok(weights);
            }
            states = [states[1], current.next(stream)?];
        }
    }
}
