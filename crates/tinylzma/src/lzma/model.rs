use std::io;

use super::range::{price_table, Decoder, Encoder, Price, BIT_PRICE, HALF};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Properties {
    lc: u8,
    lp: u8,
    pb: u8,
}

impl Properties {
    pub(super) const fn new(lc: u8, lp: u8, pb: u8) -> Self {
        Self { lc, lp, pb }
    }

    pub(super) fn read(encoded: u8) -> io::Result<Self> {
        let properties = Self::new(encoded % 9, (encoded / 9) % 5, encoded / 45);
        if properties.lc + properties.lp > 4 || properties.pb > 4 {
            return Err(super::invalid("unsupported LZMA properties"));
        }
        Ok(properties)
    }

    pub(super) fn encode(self) -> u8 {
        (self.pb * 5 + self.lp) * 9 + self.lc
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Token {
    Literal(u8),
    Copy { distance: u32, length: u16 },
    Raw(u32),
}

impl Token {
    #[inline(always)]
    pub(super) fn len(self) -> usize {
        match self {
            Self::Literal(_) => 1,
            Self::Copy { length, .. } => usize::from(length),
            Self::Raw(length) => length as usize,
        }
    }
}

pub(super) struct Model {
    lc: u8,
    lc_shift: u8,
    lp_mask: usize,
    pb_mask: usize,
    costs: &'static [u16; 2048],
    pub(super) repeats: [u32; 4],
    state: usize,
    is_copy: [[u16; 16]; 12],
    is_repeat: [u16; 12],
    repeat_slot: [[u16; 12]; 3],
    repeat_one: [[u16; 16]; 12],
    literal: Vec<[u16; 768]>,
    match_length: LengthModel,
    repeat_length: LengthModel,
    distance_slots: [[u16; 64]; 4],
    short_distances: [[u16; 32]; 10],
    distance_alignment: [u16; 16],
}

struct LengthModel {
    decisions: [u16; 2],
    low: [[u16; 8]; 16],
    middle: [[u16; 8]; 16],
    high: [u16; 256],
}

impl LengthModel {
    fn new() -> Self {
        Self {
            decisions: [HALF; 2],
            low: [[HALF; 8]; 16],
            middle: [[HALF; 8]; 16],
            high: [HALF; 256],
        }
    }

    #[inline(always)]
    fn decode(&mut self, decoder: &mut Decoder<'_>, position: usize) -> u16 {
        let extra = if decoder.bit(&mut self.decisions[0]) == 0 {
            decoder.tree_3(&mut self.low[position])
        } else if decoder.bit(&mut self.decisions[1]) == 0 {
            8 + decoder.tree_3(&mut self.middle[position])
        } else {
            16 + decoder.tree_8(&mut self.high)
        };
        extra as u16 + 2
    }

    #[inline(always)]
    fn encode(&mut self, encoder: &mut Encoder, position: usize, length: u16) {
        let extra = u32::from(length - 2);
        if extra < 8 {
            encoder.bit(&mut self.decisions[0], 0);
            encoder.tree_3(&mut self.low[position], extra);
        } else if extra < 16 {
            encoder.bit(&mut self.decisions[0], 1);
            encoder.bit(&mut self.decisions[1], 0);
            encoder.tree_3(&mut self.middle[position], extra - 8);
        } else {
            encoder.bit(&mut self.decisions[0], 1);
            encoder.bit(&mut self.decisions[1], 1);
            encoder.tree_8(&mut self.high, extra - 16);
        }
    }
}

#[inline(always)]
fn next_literal_state(state: usize) -> usize {
    match state {
        0..=3 => 0,
        4..=9 => state - 3,
        _ => state - 6,
    }
}

#[inline(always)]
fn price_matched_literal(price: &mut Price, model: &[u16; 768], predicted: u8, expected: u8) {
    let mut node = 1usize;
    let mut shift = 8u32;
    while shift > 0 {
        shift -= 1;
        let expected_bit = u32::from((expected >> shift) & 1);
        let predicted_bit = u32::from((predicted >> shift) & 1);
        let idx = (((1 + predicted_bit) as usize) << 8) + node;
        price.bit(model[idx], expected_bit);
        node = (node << 1) + expected_bit as usize;
        if expected_bit != predicted_bit {
            while shift > 0 {
                shift -= 1;
                let bit = u32::from((expected >> shift) & 1);
                price.bit(model[node], bit);
                node = (node << 1) + bit as usize;
            }
            return;
        }
    }
}

impl Model {
    pub(super) fn new(properties: Properties) -> Self {
        Self {
            lc: properties.lc,
            lc_shift: 8 - properties.lc,
            lp_mask: (1 << properties.lp) - 1,
            pb_mask: (1 << properties.pb) - 1,
            costs: price_table(),
            repeats: [0; 4],
            state: 0,
            is_copy: [[HALF; 16]; 12],
            is_repeat: [HALF; 12],
            repeat_slot: [[HALF; 12]; 3],
            repeat_one: [[HALF; 16]; 12],
            literal: vec![[HALF; 768]; 1 << (properties.lc + properties.lp)],
            match_length: LengthModel::new(),
            repeat_length: LengthModel::new(),
            distance_slots: [[HALF; 64]; 4],
            short_distances: [[HALF; 32]; 10],
            distance_alignment: [HALF; 16],
        }
    }

    #[inline]
    pub(super) fn prefer_literals(&self, bytes: &[u8], position: usize, token: Token) -> bool {
        let Token::Copy {
            distance,
            length: length @ 2..=4,
        } = token
        else {
            return false;
        };
        if distance < 128 || self.repeats.contains(&distance) {
            return false;
        }
        let mut price = Price::new(self.costs);
        let pos_state = position & self.pb_mask;
        price.bit(self.is_copy[self.state][pos_state], 1);
        price.bit(self.is_repeat[self.state], 0);
        let extra = u32::from(length - 2);
        price.bit(self.match_length.decisions[0], 0);
        price.tree_3(&self.match_length.low[pos_state], extra);

        let high = distance.ilog2();
        let slot = (high << 1) + ((distance >> (high - 1)) & 1);
        price.tree_6(&self.distance_slots[usize::from(length - 2)], slot);
        let bits = (slot >> 1) - 1;
        price.direct(bits - 4);
        price.reverse_tree_4(&self.distance_alignment, distance);
        let copy = price.total;

        price.total = 0;
        let mut state = self.state;
        for end in position..position + usize::from(length) {
            let pos_state = end & self.pb_mask;
            price.bit(self.is_copy[state][pos_state], 0);
            let previous = if end > 0 { u32::from(bytes[end - 1]) } else { 0 };
            let context =
                ((end & self.lp_mask) << self.lc) + (previous >> self.lc_shift) as usize;
            let lit_model = &self.literal[context];
            let byte = bytes[end];
            if state < 7 {
                price.tree_8(lit_model, u32::from(byte));
            } else {
                let Some(index) = end.checked_sub(self.repeats[0] as usize + 1) else {
                    return false;
                };
                price_matched_literal(&mut price, lit_model, bytes[index], byte);
            }
            state = next_literal_state(state);
        }
        // Allow for a changed prediction state on the next token.
        price.total + 2 * BIT_PRICE < copy
    }

    #[inline(always)]
    pub(super) fn decode(
        &mut self,
        decoder: &mut Decoder<'_>,
        history: &[u8],
    ) -> io::Result<Token> {
        let position = history.len() & self.pb_mask;
        let state = self.state;
        if decoder.bit(&mut self.is_copy[state][position]) == 0 {
            let value = self.decode_literal(decoder, history)?;
            self.state = next_literal_state(state);
            return Ok(Token::Literal(value));
        }

        if decoder.bit(&mut self.is_repeat[state]) == 0 {
            self.state = if state < 7 { 7 } else { 10 };
            let length = self.match_length.decode(decoder, position);
            let distance = self.decode_distance(decoder, length);
            let [first, second, third, _] = self.repeats;
            self.repeats = [distance, first, second, third];
            return Ok(Token::Copy { distance, length });
        }

        let selected = if decoder.bit(&mut self.repeat_slot[0][state]) == 0 {
            if decoder.bit(&mut self.repeat_one[state][position]) == 0 {
                self.state = if state < 7 { 9 } else { 11 };
                return Ok(Token::Copy {
                    distance: self.repeats[0],
                    length: 1,
                });
            }
            0
        } else if decoder.bit(&mut self.repeat_slot[1][state]) == 0 {
            1
        } else {
            2 + decoder.bit(&mut self.repeat_slot[2][state]) as usize
        };
        let [first, second, third, fourth] = self.repeats;
        self.repeats = match selected {
            0 => self.repeats,
            1 => [second, first, third, fourth],
            2 => [third, first, second, fourth],
            _ => [fourth, first, second, third],
        };
        self.state = if state < 7 { 8 } else { 11 };
        let length = self.repeat_length.decode(decoder, position);
        Ok(Token::Copy {
            distance: self.repeats[0],
            length,
        })
    }

    #[inline(always)]
    fn decode_literal(&mut self, decoder: &mut Decoder<'_>, history: &[u8]) -> io::Result<u8> {
        let previous = u32::from(history.last().copied().unwrap_or(0));
        let context =
            ((history.len() & self.lp_mask) << self.lc) + (previous >> self.lc_shift) as usize;
        let model = &mut self.literal[context];
        if self.state < 7 {
            return Ok(decoder.tree_8(model) as u8);
        }
        let index = history
            .len()
            .checked_sub(self.repeats[0] as usize + 1)
            .ok_or_else(|| super::invalid("invalid LZMA matched literal"))?;
        let predicted = history[index];
        let mut node = 1usize;
        let mut shift = 8u32;
        while shift > 0 {
            shift -= 1;
            let predicted_bit = u32::from((predicted >> shift) & 1);
            let idx = (((1 + predicted_bit) as usize) << 8) + node;
            let bit = decoder.bit(&mut model[idx]);
            node = (node << 1) | bit as usize;
            if bit != predicted_bit {
                while shift > 0 {
                    shift -= 1;
                    node = (node << 1) | decoder.bit(&mut model[node]) as usize;
                }
                break;
            }
        }
        Ok(node as u8)
    }

    #[inline(always)]
    fn decode_distance(&mut self, decoder: &mut Decoder<'_>, length: u16) -> u32 {
        let state = usize::from((length - 2).min(3));
        let slot = decoder.tree_6(&mut self.distance_slots[state]);
        if slot < 4 {
            return slot;
        }
        let bits = (slot >> 1) - 1;
        let base = (2 | (slot & 1)) << bits;
        let low = if slot < 14 {
            decoder.reverse_tree(&mut self.short_distances[(slot - 4) as usize], bits)
        } else {
            (decoder.direct(bits - 4) << 4)
                | decoder.reverse_tree_4(&mut self.distance_alignment)
        };
        base + low
    }

    #[inline(always)]
    pub(super) fn encode(&mut self, encoder: &mut Encoder, history: &[u8], token: Token) {
        let position = history.len() & self.pb_mask;
        let state = self.state;
        match token {
            Token::Literal(byte) => {
                encoder.bit(&mut self.is_copy[state][position], 0);
                self.encode_literal(encoder, history, byte);
                self.state = next_literal_state(state);
            }
            Token::Copy { distance, length } => {
                encoder.bit(&mut self.is_copy[state][position], 1);
                let repeat = if self.repeats[0] == distance {
                    Some(0usize)
                } else if self.repeats[1] == distance {
                    Some(1)
                } else if self.repeats[2] == distance {
                    Some(2)
                } else if self.repeats[3] == distance {
                    Some(3)
                } else {
                    None
                };
                if let Some(slot) = repeat {
                    encoder.bit(&mut self.is_repeat[state], 1);
                    if slot == 0 {
                        encoder.bit(&mut self.repeat_slot[0][state], 0);
                        if length == 1 {
                            encoder.bit(&mut self.repeat_one[state][position], 0);
                            self.state = if state < 7 { 9 } else { 11 };
                            return;
                        }
                        encoder.bit(&mut self.repeat_one[state][position], 1);
                    } else {
                        encoder.bit(&mut self.repeat_slot[0][state], 1);
                        let [first, second, third, fourth] = self.repeats;
                        if slot == 1 {
                            encoder.bit(&mut self.repeat_slot[1][state], 0);
                            self.repeats = [second, first, third, fourth];
                        } else {
                            encoder.bit(&mut self.repeat_slot[1][state], 1);
                            if slot == 2 {
                                encoder.bit(&mut self.repeat_slot[2][state], 0);
                                self.repeats = [third, first, second, fourth];
                            } else {
                                encoder.bit(&mut self.repeat_slot[2][state], 1);
                                self.repeats = [fourth, first, second, third];
                            }
                        }
                    }
                    self.state = if state < 7 { 8 } else { 11 };
                    self.repeat_length.encode(encoder, position, length);
                } else {
                    encoder.bit(&mut self.is_repeat[state], 0);
                    self.state = if state < 7 { 7 } else { 10 };
                    self.match_length.encode(encoder, position, length);
                    self.encode_distance(encoder, length, distance);
                    let [first, second, third, _] = self.repeats;
                    self.repeats = [distance, first, second, third];
                }
            }
            Token::Raw(_) => unreachable!("raw data passed to the range coder"),
        }
    }

    #[inline(always)]
    fn encode_literal(&mut self, encoder: &mut Encoder, history: &[u8], expected: u8) {
        let previous = u32::from(history.last().copied().unwrap_or(0));
        let context =
            ((history.len() & self.lp_mask) << self.lc) + (previous >> self.lc_shift) as usize;
        let model = &mut self.literal[context];
        if self.state < 7 {
            encoder.tree_8(model, u32::from(expected));
            return;
        }
        let index = history.len() - (self.repeats[0] as usize + 1);
        let predicted = history[index];
        let mut node = 1usize;
        let mut shift = 8u32;
        while shift > 0 {
            shift -= 1;
            let expected_bit = u32::from((expected >> shift) & 1);
            let predicted_bit = u32::from((predicted >> shift) & 1);
            let idx = (((1 + predicted_bit) as usize) << 8) + node;
            encoder.bit(&mut model[idx], expected_bit);
            node = (node << 1) | expected_bit as usize;
            if expected_bit != predicted_bit {
                while shift > 0 {
                    shift -= 1;
                    let bit = u32::from((expected >> shift) & 1);
                    encoder.bit(&mut model[node], bit);
                    node = (node << 1) | bit as usize;
                }
                return;
            }
        }
    }

    #[inline(always)]
    fn encode_distance(&mut self, encoder: &mut Encoder, length: u16, distance: u32) {
        let slot = if distance < 4 {
            distance
        } else {
            let high = distance.ilog2();
            (high << 1) + ((distance >> (high - 1)) & 1)
        };
        let state = usize::from((length - 2).min(3));
        encoder.tree_6(&mut self.distance_slots[state], slot);
        if slot < 4 {
            return;
        }
        let bits = (slot >> 1) - 1;
        if slot < 14 {
            encoder.reverse_tree(
                &mut self.short_distances[(slot - 4) as usize],
                bits,
                distance,
            );
        } else {
            let direct = (distance >> 4) & ((1 << (bits - 4)) - 1);
            encoder.direct(bits - 4, direct);
            encoder.reverse_tree_4(&mut self.distance_alignment, distance);
        }
    }
}
