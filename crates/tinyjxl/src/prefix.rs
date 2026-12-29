//! JPEG XL prefix-code headers and their code-length alphabet.

use tinyimg_entropy::{BitWriter, Huffman};

pub(super) const LENGTH_ORDER: [usize; 18] =
    [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
pub(super) const LENGTH_CODES: [(u16, u8); 6] =
    [(0, 2), (7, 4), (3, 3), (2, 2), (1, 2), (15, 4)];

pub(super) struct Codes {
    tree: Huffman,
    alphabet: usize,
    used: Vec<usize>,
}

impl Codes {
    pub(super) fn new(counts: &[u32]) -> Self {
        let alphabet = counts.iter().rposition(|&count| count > 0).unwrap() + 1;
        let tree = limited(&counts[..alphabet], 15);
        let used = tree
            .lengths
            .iter()
            .enumerate()
            .filter_map(|(symbol, &length)| (length != 0).then_some(symbol))
            .collect();
        Self {
            tree,
            alphabet,
            used,
        }
    }

    pub(super) fn bits(&self, counts: &[u32]) -> usize {
        if self.used.len() == 1 {
            0
        } else {
            self.tree.encoded_bits(counts)
        }
    }

    pub(super) fn alphabet(&self) -> usize {
        self.alphabet
    }

    pub(super) fn write(&self, out: &mut BitWriter, symbol: usize) {
        if self.used.len() > 1 {
            self.tree.write(out, symbol);
        }
    }

    pub(super) fn header(&self, out: &mut BitWriter) {
        if self.alphabet == 1 {
            // The decoder implies a zero-bit code for symbol zero.
            return;
        }
        if self.used.len() <= 4 {
            let mut order = self.used.clone();
            order.sort_unstable_by_key(|&symbol| (self.tree.lengths[symbol], symbol));
            out.put(1, 2);
            out.put((order.len() - 1) as u16, 2);
            let bits = (self.alphabet - 1).ilog2() as u8 + 1;
            for symbol in order {
                out.put(symbol as u16, bits);
            }
            if self.used.len() == 4 {
                out.put(u16::from(self.tree.lengths.contains(&3)), 1);
            }
            return;
        }
        complex(out, &self.tree.lengths);
    }
}

pub(super) fn alphabet(out: &mut BitWriter, alphabet: usize) {
    let value = alphabet - 1;
    out.put(u16::from(value != 0), 1);
    if value != 0 {
        let bits = value.ilog2() as u8;
        out.put(u16::from(bits), 4);
        out.put((value - (1 << bits)) as u16, bits);
    }
}

fn limited(counts: &[u32], max: u8) -> Huffman {
    if let Some(tree) = Huffman::from_counts(counts, max) {
        return tree;
    }
    let mut adjusted = counts.to_vec();
    loop {
        for count in &mut adjusted {
            *count = count.div_ceil(2);
        }
        if let Some(tree) = Huffman::from_counts(&adjusted, max) {
            return tree;
        }
    }
}

fn complex(out: &mut BitWriter, lengths: &[u8]) {
    let mut stream = Vec::new();
    let mut i = 0;
    while i < lengths.len() {
        if lengths[i] != 0 {
            stream.push((usize::from(lengths[i]), 0));
            i += 1;
            continue;
        }
        let mut run = lengths[i..]
            .iter()
            .take_while(|&&length| length == 0)
            .count();
        i += run;
        if run < 3 {
            stream.extend(std::iter::repeat_n((0, 0), run));
            continue;
        }
        let start = stream.len();
        while run > 10 {
            stream.push((17, ((run - 3) % 8) as u16));
            run = (run - 3) / 8 + 2;
        }
        stream.push((17, (run - 3) as u16));
        stream[start..].reverse();
    }
    let mut counts = [0; 18];
    for &(symbol, _) in &stream {
        counts[symbol] += 1;
    }
    if counts.iter().filter(|&&count| count != 0).count() == 1 {
        // Keep the code-length table complete, even for balanced prefix codes.
        let empty = counts.iter().position(|&count| count == 0).unwrap();
        counts[empty] = 1;
    }
    let tree = limited(&counts, 5);
    let last = LENGTH_ORDER
        .iter()
        .rposition(|&symbol| tree.lengths[symbol] != 0)
        .unwrap();
    out.put(0, 2);
    for &symbol in &LENGTH_ORDER[..=last] {
        let (bits, width) = LENGTH_CODES[usize::from(tree.lengths[symbol])];
        out.put(bits, width);
    }
    for (symbol, extra) in stream {
        tree.write(out, symbol);
        if symbol == 17 {
            out.put(extra, 3);
        }
    }
}
