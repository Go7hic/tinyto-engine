//! Bounded LZ77 search within a Modular channel and group.

use super::{MAX_COPY, MIN_COPY};

const HASH_BITS: u32 = 12;
const EMPTY: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub(super) struct Token {
    pub value: u16,
    pub distance: Option<u16>,
}

pub(super) struct Matcher {
    heads: [u32; 1 << HASH_BITS],
    previous: Vec<u32>,
}

impl Default for Matcher {
    fn default() -> Self {
        Self {
            heads: [EMPTY; 1 << HASH_BITS],
            previous: Vec::new(),
        }
    }
}

impl Matcher {
    pub fn parse(&mut self, values: &[u16], width: usize, output: &mut Vec<Token>) {
        self.parse_mode::<false>(values, width, output);
    }

    pub fn parse_refined(&mut self, values: &[u16], width: usize, output: &mut Vec<Token>) {
        self.parse_mode::<true>(values, width, output);
    }

    fn parse_mode<const REFINED: bool>(
        &mut self,
        values: &[u16],
        width: usize,
        output: &mut Vec<Token>,
    ) {
        self.heads.fill(EMPTY);
        self.previous.resize(values.len(), EMPTY);
        let mut pos = 0;
        while pos < values.len() {
            let (mut best_length, best_distance) = self.find::<REFINED>(values, width, pos);
            if REFINED && best_length != 0 && best_length < 256 && pos + 1 < values.len() {
                let next = self.find::<REFINED>(values, width, pos + 1).0;
                if next > best_length + 1 {
                    best_length = 0;
                }
            }
            let consumed = if best_length != 0 {
                output.push(Token {
                    value: (best_length - MIN_COPY) as u16,
                    distance: Some(distance_code(best_distance, width)),
                });
                best_length
            } else {
                output.push(Token {
                    value: values[pos],
                    distance: None,
                });
                1
            };
            let end = pos + consumed;
            // Keep both edges without inserting every pixel in a long span.
            let retain = if REFINED { 128 } else { 8 };
            let remember = consumed.min(retain);
            let edge = end.saturating_sub(retain).max(pos + remember);
            for i in (pos..pos + remember).chain(edge..end) {
                if i + 4 > values.len() {
                    break;
                }
                let slot = &mut self.heads[hash(&values[i..])];
                self.previous[i] = *slot;
                *slot = i as u32;
            }
            pos = end;
        }
    }

    fn find<const REFINED: bool>(
        &self,
        values: &[u16],
        width: usize,
        pos: usize,
    ) -> (usize, usize) {
        let rest = &values[pos..values.len().min(pos + MAX_COPY)];
        // Short copies at ordinary distances compete with cheap literal symbols.
        let mut best_length = 0;
        let mut best_distance = 0;
        if pos != 0 && rest[0] == values[pos - 1] {
            let run = rest.iter().take_while(|&&v| v == rest[0]).count();
            if run > MIN_COPY {
                best_length = run;
                best_distance = 1;
            }
        }
        if rest.len() >= 4 && best_length < 64 {
            let mut candidate = self.heads[hash(rest)];
            for _ in 0..if REFINED { 64 } else { 8 } {
                if candidate == EMPTY {
                    break;
                }
                let start = candidate as usize;
                candidate = self.previous[start];
                let distance = pos - start;
                if distance > usize::from(u16::MAX) - 119 {
                    break;
                }
                let threshold = best_length.max(
                    if distance == width || (REFINED && distance_code(distance, width) < 120) {
                        3
                    } else if REFINED {
                        5
                    } else {
                        7
                    },
                );
                if threshold >= rest.len() {
                    break;
                }
                let source = &values[start..];
                if rest[threshold] != source[threshold] || rest[..4] != source[..4] {
                    continue;
                }
                let length = 4 + matching(&rest[4..], &source[4..]);
                if length > threshold {
                    best_length = length;
                    best_distance = distance;
                    if length >= if REFINED { 1024 } else { 64 } {
                        break;
                    }
                }
            }
        }
        (best_length, best_distance)
    }
}

fn hash(values: &[u16]) -> usize {
    let key = u32::from(values[0]).wrapping_mul(0x1e35_a7bd)
        ^ u32::from(values[1]).wrapping_mul(0x9e37_79b1)
        ^ u32::from(values[2]).wrapping_mul(0x85eb_ca6b)
        ^ u32::from(values[3]).wrapping_mul(0xc2b2_ae35);
    (key >> (32 - HASH_BITS)) as usize
}

fn matching(a: &[u16], b: &[u16]) -> usize {
    a.iter()
        .zip(b)
        .take_while(|(left, right)| left == right)
        .count()
}

fn distance_code(distance: usize, width: usize) -> u16 {
    match distance {
        1 => 1,
        d if d == width => 0,
        2 => 5,
        3 => 13,
        4 => 23,
        d if d == width + 1 => 2,
        d if d + 1 == width => 3,
        d => (d + 119) as u16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(tokens: &[Token], width: usize) -> Vec<u16> {
        let mut result = Vec::new();
        for &Token { value, distance } in tokens {
            if let Some(code) = distance {
                let distance = match code {
                    0 => width,
                    1 => 1,
                    2 => width + 1,
                    3 => width - 1,
                    5 => 2,
                    13 => 3,
                    23 => 4,
                    _ => usize::from(code) - 119,
                };
                assert!(distance != 0 && distance <= result.len());
                let length = usize::from(value) + MIN_COPY;
                assert!(length <= MAX_COPY);
                for _ in 0..length {
                    result.push(result[result.len() - distance]);
                }
            } else {
                result.push(value);
            }
        }
        result
    }

    #[test]
    fn refined_parse_delays_a_copy_for_a_longer_match() {
        let mut values: Vec<u16> = (1..=12).collect();
        values.extend([300, 301, 302, 303, 99]);
        values.extend(1..=7);
        values.extend([400, 401, 402, 403]);
        let start = values.len();
        values.push(99);
        values.extend(1..=12);
        let mut matcher = Matcher::default();
        let mut tokens = Vec::new();
        matcher.parse_refined(&values, 64, &mut tokens);
        let mut at = 0;
        let mut delayed = false;
        for token in &tokens {
            if at == start {
                assert!(token.distance.is_none());
                assert_eq!(token.value, 99);
                delayed = true;
            }
            at += if token.distance.is_some() {
                usize::from(token.value) + MIN_COPY
            } else {
                1
            };
        }
        assert!(delayed);
        assert_eq!(decode(&tokens, 64), values);
    }

    #[test]
    fn both_parsers_preserve_overlaps_copy_limits_and_reused_state() {
        let cases = [
            Vec::new(),
            vec![9],
            vec![7; 2 * MAX_COPY + 19],
            (0..512 * 512).map(|i| (i % 257) as u16).collect(),
            (0..70_000)
                .map(|i| ((i / 31 + i % 5) % 17) as u16)
                .collect(),
        ];
        let mut matcher = Matcher::default();
        for width in [1, 2, 7, 31, 512] {
            for values in &cases {
                for refined in [false, true] {
                    let mut tokens = Vec::new();
                    if refined {
                        matcher.parse_refined(values, width, &mut tokens);
                    } else {
                        matcher.parse(values, width, &mut tokens);
                    }
                    assert_eq!(decode(&tokens, width), *values);
                }
            }
        }
    }
}
