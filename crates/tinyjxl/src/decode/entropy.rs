use super::{prefix, Bits, DecodeError, Result};
use tinyimg_entropy::SPATIAL_DISTANCES;
use crate::ans::{self, PRECISION, SIGNATURE, TOTAL};
use crate::photo::Uint;
use prefix::Prefix;

const MAX_HISTOGRAMS: usize = 256;
const WINDOW: usize = 1 << 20;

pub(super) struct Coding {
    map: Vec<usize>,
    integers: Vec<Uint>,
    models: Models,
    copy: Option<Lz77>,
}

#[derive(Clone, Copy)]
struct Lz77 {
    threshold: usize,
    min_length: usize,
    length: Uint,
}

enum Models {
    Prefix(Vec<Prefix>),
    Ans(Vec<Ans>),
}

struct Ans {
    frequencies: Vec<u32>,
    slots: Vec<(u16, u16)>,
}

impl Coding {
    pub(super) fn read(bits: &mut Bits<'_>, contexts: usize) -> Result<Self> {
        Self::read_with_copy(bits, contexts, true)
    }

    fn read_with_copy(bits: &mut Bits<'_>, contexts: usize, allow_copy: bool) -> Result<Self> {
        if contexts == 0 {
            return Err(DecodeError::Invalid);
        }
        let copy = if bits.take(1)? != 0 {
            if !allow_copy {
                return Err(DecodeError::Invalid);
            }
            Some(Lz77 {
                threshold: bits.u32([(224, 0), (512, 0), (4096, 0), (8, 15)])? as usize,
                min_length: bits.u32([(3, 0), (4, 0), (5, 2), (9, 8)])? as usize,
                length: read_uint(bits, 8)?,
            })
        } else {
            None
        };
        let map = read_map(bits, contexts + usize::from(copy.is_some()))?;
        let count = map.iter().max().copied().unwrap_or(0) + 1;
        let prefix = bits.take(1)? != 0;
        let log = if prefix { 15 } else { bits.take(2)? as u8 + 5 };
        let integers = (0..count)
            .map(|_| read_uint(bits, log))
            .collect::<Result<Vec<_>>>()?;
        let models = if prefix {
            let alphabets = (0..count)
                .map(|_| prefix::alphabet(bits))
                .collect::<Result<Vec<_>>>()?;
            Models::Prefix(
                alphabets
                    .into_iter()
                    .map(|alphabet| Prefix::read(bits, alphabet))
                    .collect::<Result<_>>()?,
            )
        } else {
            Models::Ans(
                (0..count)
                    .map(|_| Ans::read(bits, 1 << log))
                    .collect::<Result<_>>()?,
            )
        };
        Ok(Self {
            map,
            integers,
            models,
            copy,
        })
    }

    pub(super) fn start(&self, bits: &mut Bits<'_>) -> Result<u32> {
        if matches!(self.models, Models::Ans(_)) {
            let state = bits.take(32)?;
            if state < 1 << 16 {
                return Err(DecodeError::Invalid);
            }
            Ok(state)
        } else {
            Ok(SIGNATURE)
        }
    }

    pub(super) fn has_copy(&self) -> bool {
        self.copy.is_some()
    }

    pub(super) fn finish(&self, state: u32) -> Result<()> {
        if state != SIGNATURE {
            return Err(DecodeError::Invalid);
        }
        Ok(())
    }

    fn token(&self, bits: &mut Bits<'_>, state: &mut u32, context: usize) -> Result<(usize, Uint)> {
        let model = *self.map.get(context).ok_or(DecodeError::Invalid)?;
        let symbol = match &self.models {
            Models::Prefix(models) => models[model].symbol(bits)?,
            Models::Ans(models) => models[model].symbol(bits, state)?,
        };
        Ok((usize::from(symbol), self.integers[model]))
    }

    pub(super) fn value(
        &self,
        bits: &mut Bits<'_>,
        state: &mut u32,
        context: usize,
    ) -> Result<u32> {
        let (symbol, integer) = self.token(bits, state, context)?;
        value(bits, integer, symbol)
    }
}

pub(super) fn read_map(bits: &mut Bits<'_>, contexts: usize) -> Result<Vec<usize>> {
    if contexts == 1 {
        return Ok(vec![0]);
    }
    let map = if bits.take(1)? != 0 {
        let width = bits.take(2)? as u8;
        (0..contexts)
            .map(|_| bits.take(width).map(|value| value as usize))
            .collect::<Result<Vec<_>>>()?
    } else {
        let mtf = bits.take(1)? != 0;
        // A copied map uses two contexts for its symbols and distances. Those
        // two entries cannot themselves use LZ77, which bounds the nesting.
        let coding = Coding::read_with_copy(bits, 1, contexts > 2)?;
        let mut symbols = Symbols::new(*bits, &coding, 0, contexts)?;
        let mut map = Vec::with_capacity(contexts);
        let mut recent: [usize; MAX_HISTOGRAMS] = std::array::from_fn(|i| i);
        for _ in 0..contexts {
            let index = symbols.next(0)? as usize;
            if index >= MAX_HISTOGRAMS {
                return Err(DecodeError::Invalid);
            }
            let entry = if mtf {
                let value = recent[index];
                recent.copy_within(..index, 1);
                recent[0] = value;
                value
            } else {
                index
            };
            map.push(entry);
        }
        *bits = symbols.complete_exact()?;
        map
    };
    let mut seen = [false; MAX_HISTOGRAMS];
    for &index in &map {
        seen[index] = true;
    }
    if let Some(last) = seen.iter().rposition(|&v| v) {
        if seen[..last].contains(&false) {
            return Err(DecodeError::Invalid);
        }
    }
    Ok(map)
}

pub(super) struct Symbols<'a, 'b> {
    coding: &'a Coding,
    bits: Bits<'b>,
    state: u32,
    stride: usize,
    remaining: usize,
    history: Vec<u32>,
    head: usize,
    copy_left: usize,
    distance: usize,
}

impl<'a, 'b> Symbols<'a, 'b> {
    pub(super) fn new(
        mut bits: Bits<'b>,
        coding: &'a Coding,
        stride: usize,
        limit: usize,
    ) -> Result<Self> {
        let state = coding.start(&mut bits)?;
        let mut history = Vec::new();
        if coding.has_copy() {
            history
                .try_reserve_exact(WINDOW.min(limit))
                .map_err(|_| DecodeError::Allocation)?;
        }
        Ok(Self {
            coding,
            bits,
            state,
            stride,
            remaining: limit,
            history,
            head: 0,
            copy_left: 0,
            distance: 0,
        })
    }

    pub(super) fn next(&mut self, context: usize) -> Result<u32> {
        if self.remaining == 0 {
            return Err(DecodeError::Invalid);
        }
        let value = if self.copy_left == 0 {
            let (symbol, integer) = self
                .coding
                .token(&mut self.bits, &mut self.state, context)?;
            if let Some(copy) = self.coding.copy.filter(|copy| symbol >= copy.threshold) {
                let length = value(&mut self.bits, copy.length, symbol - copy.threshold)? as usize
                    + copy.min_length;
                if length > self.remaining {
                    return Err(DecodeError::Invalid);
                }
                let code =
                    self.coding
                        .value(&mut self.bits, &mut self.state, self.coding.map.len() - 1)?
                        as usize;
                self.distance = self.distance(code).min(self.history.len());
                self.copy_left = length;
                self.copied()
            } else {
                value(&mut self.bits, integer, symbol)?
            }
        } else {
            self.copied()
        };
        if self.coding.has_copy() {
            if self.history.len() == WINDOW {
                self.history[self.head] = value;
            } else {
                self.history.push(value);
            }
            self.head = (self.head + 1) % WINDOW;
        }
        self.remaining -= 1;
        Ok(value)
    }

    fn distance(&self, code: usize) -> usize {
        if self.stride == 0 {
            return code + 1;
        }
        if let Some(&(x, y)) = SPATIAL_DISTANCES.get(code) {
            (x + y * self.stride as isize).max(1) as usize
        } else {
            code + 1 - SPATIAL_DISTANCES.len()
        }
    }

    fn copied(&mut self) -> u32 {
        self.copy_left -= 1;
        if self.distance == 0 {
            0
        } else {
            self.history[(self.head + WINDOW - self.distance) % WINDOW]
        }
    }

    pub(super) fn complete(self) -> Result<Bits<'b>> {
        if self.copy_left != 0 {
            return Err(DecodeError::Invalid);
        }
        self.coding.finish(self.state)?;
        Ok(self.bits)
    }

    pub(super) fn complete_exact(self) -> Result<Bits<'b>> {
        if self.remaining != 0 {
            return Err(DecodeError::Invalid);
        }
        self.complete()
    }

    pub(super) fn finish(self) -> Result<()> {
        self.complete_exact()?.finish()
    }
}

fn read_uint(bits: &mut Bits<'_>, log_alphabet: u8) -> Result<Uint> {
    let split = bits.take((log_alphabet.ilog2() + 1) as u8)? as u8;
    if split > log_alphabet {
        return Err(DecodeError::Invalid);
    }
    if split == log_alphabet || split == 0 {
        return Ok(Uint(split, 0, 0));
    }
    let high = bits.take((split.ilog2() + 1) as u8)? as u8;
    let remaining = split.checked_sub(high).ok_or(DecodeError::Invalid)?;
    let width = remaining.checked_ilog2().map_or(0, |log| log as u8 + 1);
    let low = bits.take(width)? as u8;
    if low > remaining {
        return Err(DecodeError::Invalid);
    }
    Ok(Uint(split, high, low))
}

pub(super) fn value(
    bits: &mut Bits<'_>,
    Uint(split, high, low): Uint,
    token: usize,
) -> Result<u32> {
    let split_token = 1usize << split;
    if token < split_token {
        return Ok(token as u32);
    }
    let extra = token - split_token;
    let log = usize::from(split) + (extra >> (high + low));
    if log > 30 {
        return Err(DecodeError::Invalid);
    }
    let width = (log - usize::from(high + low)) as u8;
    let bottom = extra & ((1 << low) - 1);
    let top = (extra >> low) & ((1 << high) - 1);
    let middle = bits.take(width)? as usize;
    Ok(((1usize << log) | (top << (width + low)) | (middle << low) | bottom) as u32)
}

pub(super) fn signed(value: u32) -> i32 {
    ((value >> 1) as i32) ^ -((value & 1) as i32)
}

impl Ans {
    fn read(bits: &mut Bits<'_>, alphabet: usize) -> Result<Self> {
        let frequencies = if bits.take(1)? != 0 {
            let double = bits.take(1)? != 0;
            let a = varuint(bits)?;
            if a >= alphabet {
                return Err(DecodeError::Invalid);
            }
            if double {
                let b = varuint(bits)?;
                let first = bits.take(PRECISION as u8)?;
                if b >= alphabet || a == b {
                    return Err(DecodeError::Invalid);
                }
                let mut counts = vec![0; a.max(b) + 1];
                counts[a] = first;
                counts[b] = TOTAL as u32 - first;
                counts
            } else {
                let mut counts = vec![0; a + 1];
                counts[a] = TOTAL as u32;
                counts
            }
        } else if bits.take(1)? != 0 {
            let count = varuint(bits)? + 1;
            if count > alphabet {
                return Err(DecodeError::Invalid);
            }
            (0..count)
                .map(|index| (TOTAL / count + usize::from(index < TOTAL % count)) as u32)
                .collect()
        } else {
            read_histogram(bits, alphabet)?
        };
        let slots = ans::slot_symbols(&frequencies, alphabet);
        Ok(Self { frequencies, slots })
    }

    fn symbol(&self, bits: &mut Bits<'_>, state: &mut u32) -> Result<u16> {
        let (symbol, rank) = self.slots[*state as usize & (TOTAL - 1)];
        *state = (*state >> PRECISION) * self.frequencies[usize::from(symbol)] + u32::from(rank);
        if *state < 1 << 16 {
            *state = (*state << 16) | bits.take(16)?;
        }
        Ok(symbol)
    }
}

fn read_histogram(bits: &mut Bits<'_>, alphabet: usize) -> Result<Vec<u32>> {
    let mut width = 0;
    while width < 3 && bits.take(1)? != 0 {
        width += 1;
    }
    let shift = ((1 << width) - 1) + bits.take(width)? as u8;
    if shift > 13 {
        return Err(DecodeError::Invalid);
    }
    let count = varuint(bits)? + 3;
    if count > alphabet {
        return Err(DecodeError::Invalid);
    }
    let mut logs = Vec::with_capacity(count);
    let mut omitted = 0;
    let mut greatest = 0;
    while logs.len() < count {
        let log = prefix::fixed_symbol(bits, &ans::LOG_CODES)? as u8;
        if log == 13 {
            let repeat = varuint(bits)? + 4;
            if logs.is_empty() || repeat > count - logs.len() {
                return Err(DecodeError::Invalid);
            }
            logs.extend(std::iter::repeat_n(None, repeat));
        } else {
            if log > greatest {
                omitted = logs.len();
                greatest = log;
            }
            logs.push(Some(log));
        }
    }
    if greatest == 0 || logs.get(omitted + 1) == Some(&None) {
        return Err(DecodeError::Invalid);
    }
    let mut frequencies = Vec::with_capacity(count);
    let mut accounted = 0u32;
    for (index, log) in logs.into_iter().enumerate() {
        let frequency = match log {
            _ if index == omitted => 0,
            None => *frequencies.last().ok_or(DecodeError::Invalid)?,
            Some(0) => 0,
            Some(log) => {
                let log = log - 1;
                let width = ans::Model::mantissa_bits(log, shift);
                (1 << log) + (bits.take(width)? << (log - width))
            }
        };
        accounted += frequency;
        frequencies.push(frequency);
    }
    frequencies[omitted] = (TOTAL as u32)
        .checked_sub(accounted)
        .filter(|&count| count != 0)
        .ok_or(DecodeError::Invalid)?;
    Ok(frequencies)
}

fn varuint(bits: &mut Bits<'_>) -> Result<usize> {
    if bits.take(1)? == 0 {
        return Ok(0);
    }
    let width = bits.take(3)? as u8;
    Ok((1 << width) + bits.take(width)? as usize)
}
