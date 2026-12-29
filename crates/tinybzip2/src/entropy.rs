use super::bits::{Reader, Writer};
use super::transform::SYMBOLS;
use super::{invalid, io};

const GROUP: usize = 50;
const MAX_WIDTH: usize = 20;
const QUICK_WIDTH: u8 = 12;

pub(super) struct Coding {
    pub(super) tokens: Vec<u16>,
    pub(super) tables: Vec<Vec<u8>>,
}

pub(super) fn read(bits: &mut Reader<'_>, alphabet: usize, capacity: usize) -> io::Result<Coding> {
    let count = bits.get(3)? as usize;
    let size = bits.get(15)? as usize;
    if !(2..=6).contains(&count) || size == 0 {
        return Err(invalid("invalid bzip2 Huffman group count"));
    }
    let mut recent = [0, 1, 2, 3, 4, 5];
    let mut selectors = Vec::with_capacity(size);
    for _ in 0..size {
        let mut position = 0;
        while bits.get(1)? != 0 {
            position += 1;
            if position >= count {
                return Err(invalid("invalid bzip2 Huffman selector"));
            }
        }
        let table = recent[position];
        selectors.push(table);
        recent.copy_within(..position, 1);
        recent[0] = table;
    }
    let mut tables = Vec::with_capacity(count);
    let mut decoders = Vec::with_capacity(count);
    for _ in 0..count {
        let mut lengths = Vec::with_capacity(alphabet);
        let mut width = bits.get(5)? as i32;
        for _ in 0..alphabet {
            loop {
                if !(1..=MAX_WIDTH as i32).contains(&width) {
                    return Err(invalid("invalid bzip2 Huffman length"));
                }
                if bits.get(1)? == 0 {
                    break;
                }
                width += if bits.get(1)? == 0 { 1 } else { -1 };
            }
            lengths.push(width as u8);
        }
        decoders.push(Decoder::new(&lengths)?);
        tables.push(lengths);
    }
    let mut tokens = Vec::with_capacity((size * GROUP).min(capacity + 1));
    let eob = (alphabet - 1) as u16;
    let max_tokens = capacity + 1;
    for table in selectors {
        let decoder = &decoders[table];
        if tokens.len() + GROUP <= max_tokens {
            for _ in 0..GROUP {
                let symbol = decoder.read(bits)?;
                tokens.push(symbol);
                if symbol == eob {
                    return Ok(Coding { tokens, tables });
                }
            }
        } else {
            for _ in 0..GROUP {
                let symbol = decoder.read(bits)?;
                if tokens.len() >= max_tokens {
                    return Err(invalid("bzip2 tokens exceed block capacity"));
                }
                tokens.push(symbol);
                if symbol == eob {
                    return Ok(Coding { tokens, tables });
                }
            }
        }
    }
    Err(invalid("bzip2 Huffman selectors ended before the block"))
}

struct Decoder {
    quick: [u16; 1 << QUICK_WIDTH],
    symbols: Vec<u16>,
    first: [u32; MAX_WIDTH + 1],
    offsets: [usize; MAX_WIDTH + 1],
    counts: [u32; MAX_WIDTH + 1],
}

impl Decoder {
    fn new(lengths: &[u8]) -> io::Result<Self> {
        let mut counts = [0; MAX_WIDTH + 1];
        for &length in lengths {
            counts[usize::from(length)] += 1;
        }
        let mut first = [0; MAX_WIDTH + 1];
        let mut offsets = [0; MAX_WIDTH + 1];
        for width in 1..=MAX_WIDTH {
            first[width] = (first[width - 1] + counts[width - 1]) << 1;
            offsets[width] = offsets[width - 1] + counts[width - 1] as usize;
            if first[width] + counts[width] > 1 << width {
                return Err(invalid("oversubscribed bzip2 Huffman lengths"));
            }
        }
        let mut symbols = vec![0; lengths.len()];
        let mut codes = first;
        let mut quick = [0; 1 << QUICK_WIDTH];
        for (symbol, &width) in lengths.iter().enumerate() {
            let code = &mut codes[usize::from(width)];
            let index = offsets[usize::from(width)] + (*code - first[usize::from(width)]) as usize;
            symbols[index] = symbol as u16;
            if width <= QUICK_WIDTH {
                let pad = QUICK_WIDTH - width;
                let start = (*code as usize) << pad;
                quick[start..start + (1 << pad)].fill((symbol as u16) << 5 | u16::from(width));
            }
            *code += 1;
        }
        Ok(Self {
            quick,
            symbols,
            first,
            offsets,
            counts,
        })
    }

    #[inline(always)]
    fn read(&self, bits: &mut Reader<'_>) -> io::Result<u16> {
        let word = bits.peek_20()?;
        let entry = self.quick[(word >> (MAX_WIDTH as u8 - QUICK_WIDTH)) as usize];
        if entry != 0 {
            bits.consume((entry & 31) as u8);
            return Ok(entry >> 5);
        }
        self.read_slow(bits, word)
    }

    #[cold]
    #[inline(never)]
    fn read_slow(&self, bits: &mut Reader<'_>, word: u32) -> io::Result<u16> {
        for width in usize::from(QUICK_WIDTH) + 1..=MAX_WIDTH {
            let code = word >> (MAX_WIDTH - width);
            let index = code.wrapping_sub(self.first[width]);
            if index < self.counts[width] {
                bits.consume(width as u8);
                return Ok(self.symbols[self.offsets[width] + index as usize]);
            }
        }
        Err(invalid("invalid bzip2 Huffman code"))
    }
}

pub(super) struct Plan {
    pub(super) bits: usize,
    tables: Vec<Vec<u8>>,
    selectors: Vec<u8>,
}

impl Plan {
    pub(super) fn write(&self, tokens: &[u16], writer: &mut Writer) {
        writer.bytes.reserve(self.bits / 8 + 16);
        writer.put(self.tables.len() as u64, 3);
        writer.put(self.selectors.len() as u64, 15);
        let mut recent = [0, 1, 2, 3, 4, 5];
        for &selector in &self.selectors {
            let position = move_to_front(&mut recent, selector);
            writer.put_masked((1 << (position + 1)) - 2, position as u8 + 1);
        }
        let encoded_tables: Vec<Vec<(u32, u8)>> = self
            .tables
            .iter()
            .map(|table| {
                codes(table)
                    .into_iter()
                    .zip(table.iter().copied())
                    .collect()
            })
            .collect();
        for lengths in &self.tables {
            let mut previous = lengths[0];
            writer.put_masked(u64::from(previous), 5);
            for &length in lengths {
                let change = if length > previous { 2 } else { 3 };
                for _ in 0..length.abs_diff(previous) {
                    writer.put_masked(change, 2);
                }
                writer.put_masked(0, 1);
                previous = length;
            }
        }
        for (symbols, &selector) in tokens.chunks(GROUP).zip(&self.selectors) {
            let table = &encoded_tables[usize::from(selector)];
            for &symbol in symbols {
                let (code, len) = table[usize::from(symbol)];
                writer.put_masked(u64::from(code), len);
            }
        }
    }
}

fn codes(lengths: &[u8]) -> Vec<u32> {
    let mut counts = [0; MAX_WIDTH + 1];
    for &length in lengths {
        counts[usize::from(length)] += 1;
    }
    let mut next = [0; MAX_WIDTH + 1];
    for width in 1..=MAX_WIDTH {
        next[width] = (next[width - 1] + counts[width - 1]) << 1;
    }
    lengths
        .iter()
        .map(|&length| {
            let code = &mut next[usize::from(length)];
            let assigned = *code;
            *code += 1;
            assigned
        })
        .collect()
}

pub(super) fn optimize(
    tokens: &[u16],
    alphabet: usize,
    seed: Option<&[Vec<u8>]>,
    rounds: usize,
) -> Plan {
    let groups = Groups::new(tokens);
    if let Some(tables) = seed {
        return fit(&groups, alphabet, tables.to_vec(), rounds);
    }
    let count = match tokens.len() {
        0..=199 => 2,
        200..=599 => 3,
        600..=1199 => 4,
        1200..=2399 => 5,
        _ => 6,
    };
    // Train a size-stable candidate before charging for selector moves.
    let mut tables = initial_tables(&groups.totals[..alphabet], count);
    let mut assignments = Vec::new();
    for _ in 0..4 {
        let (selectors, _, counts) = groups.select::<false, true>(&tables);
        tables = trained_tables(&counts[..count], alphabet);
        assignments = selectors;
    }
    let bits = groups.price(&tables, &assignments);
    let refined = fit(&groups, alphabet, tables.clone(), rounds.saturating_sub(4));
    if refined.bits < bits {
        refined
    } else {
        Plan {
            bits,
            tables,
            selectors: assignments,
        }
    }
}

fn fit(groups: &Groups, alphabet: usize, mut tables: Vec<Vec<u8>>, rounds: usize) -> Plan {
    let mut best = None::<Plan>;
    for round in 0..=rounds {
        let (selectors, bits, frequency) = if round == rounds {
            groups.select::<true, false>(&tables)
        } else {
            groups.select::<true, true>(&tables)
        };
        if best.as_ref().is_none_or(|plan| bits < plan.bits) {
            best = Some(Plan {
                tables: tables.clone(),
                selectors,
                bits,
            });
        }
        if round == rounds {
            break;
        }
        let refined = trained_tables(&frequency[..tables.len()], alphabet);
        if refined == tables {
            break;
        }
        tables = refined;
    }
    best.unwrap()
}

fn trained_tables(counts: &[[u32; SYMBOLS]], alphabet: usize) -> Vec<Vec<u8>> {
    counts
        .iter()
        .map(|counts| lengths(&counts[..alphabet]))
        .collect()
}

fn initial_tables(frequency: &[u32], count: usize) -> Vec<Vec<u8>> {
    let mut tables = Vec::with_capacity(count);
    let mut remaining = frequency.iter().sum::<u32>();
    let mut start = 0;
    for groups_left in (1..=count).rev() {
        let mut end = start;
        let target = remaining / groups_left as u32;
        let mut mass = 0;
        while end < frequency.len() && mass < target {
            mass += frequency[end];
            end += 1;
        }
        if groups_left > 1 && (count - groups_left) % 2 != 0 && end > start + 1 {
            end -= 1;
            mass -= frequency[end];
        }
        let mut prices = vec![15; frequency.len()];
        prices[start..end].fill(0);
        tables.push(prices);
        remaining -= mass;
        start = end;
    }
    tables.reverse();
    tables
}

struct Groups {
    records: Vec<(u16, u8)>,
    ends: Vec<usize>,
    totals: [u32; SYMBOLS],
}

impl Groups {
    fn new(tokens: &[u16]) -> Self {
        let mut totals = [0; SYMBOLS];
        let mut counts = [0; SYMBOLS];
        let mut records = Vec::with_capacity(tokens.len());
        let mut ends = Vec::with_capacity(tokens.len().div_ceil(GROUP));
        for group in tokens.chunks(GROUP) {
            for &token in group {
                counts[usize::from(token)] += 1;
            }
            for &token in group {
                let count = std::mem::take(&mut counts[usize::from(token)]);
                if count != 0 {
                    totals[usize::from(token)] += u32::from(count);
                    records.push((token, count));
                }
            }
            ends.push(records.len());
        }
        Self {
            records,
            ends,
            totals,
        }
    }

    fn price(&self, tables: &[Vec<u8>], selectors: &[u8]) -> usize {
        let mut recent = [0, 1, 2, 3, 4, 5];
        let mut bits = header_bits(tables);
        let mut start = 0;
        for (&end, &selector) in self.ends.iter().zip(selectors) {
            let lengths = &tables[usize::from(selector)];
            bits += move_to_front(&mut recent, selector) + 1;
            for &(symbol, count) in &self.records[start..end] {
                bits += usize::from(lengths[usize::from(symbol)]) * usize::from(count);
            }
            start = end;
        }
        bits
    }

    fn select<const PRICE_SELECTORS: bool, const TRAIN: bool>(
        &self,
        tables: &[Vec<u8>],
    ) -> (Vec<u8>, usize, [[u32; SYMBOLS]; 6]) {
        let mut selectors = Vec::with_capacity(self.ends.len());
        let mut frequency = [[0; SYMBOLS]; 6];
        let mut recent = [0, 1, 2, 3, 4, 5];
        let mut start = 0;
        let mut bits = if PRICE_SELECTORS { header_bits(tables) } else { 0 };
        let mut packed = [[0u64; 2]; SYMBOLS];
        for (table, lengths) in tables.iter().enumerate() {
            for (word, &length) in packed.iter_mut().zip(lengths) {
                word[table / 4] |= u64::from(length) << (16 * (table % 4));
            }
        }
        for &end in &self.ends {
            let records = &self.records[start..end];
            // With at most 50 symbols and 20 bits each, sums stay within
            // their 16-bit lanes when pricing all codebooks together.
            let mut low = 0u64;
            let mut high = 0u64;
            for &(symbol, count) in records {
                let [first, second] = packed[usize::from(symbol)];
                low += first * u64::from(count);
                high += second * u64::from(count);
            }
            let costs = [
                low as u16,
                (low >> 16) as u16,
                (low >> 32) as u16,
                (low >> 48) as u16,
                high as u16,
                (high >> 16) as u16,
            ];
            let table = if PRICE_SELECTORS {
                let (position, &table) = recent[..tables.len()]
                    .iter()
                    .enumerate()
                    .min_by_key(|&(position, table)| {
                        usize::from(costs[usize::from(*table)]) + position
                    })
                    .unwrap();
                recent.copy_within(..position, 1);
                recent[0] = table;
                bits += usize::from(costs[usize::from(table)]) + position + 1;
                table
            } else {
                costs[..tables.len()]
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, bits)| bits)
                    .unwrap()
                    .0 as u8
            };
            if TRAIN {
                let freq = &mut frequency[usize::from(table)];
                for &(symbol, count) in records {
                    freq[usize::from(symbol)] += u32::from(count);
                }
            }
            selectors.push(table);
            start = end;
        }
        (selectors, bits, frequency)
    }
}

fn header_bits(tables: &[Vec<u8>]) -> usize {
    18 + tables
        .iter()
        .map(|table| {
            5 + table.len()
                + 2 * table
                    .windows(2)
                    .map(|pair| usize::from(pair[0].abs_diff(pair[1])))
                    .sum::<usize>()
        })
        .sum::<usize>()
}

fn lengths(counts: &[u32]) -> Vec<u8> {
    let mut weights: Vec<_> = counts.iter().map(|&count| count.max(1)).collect();
    loop {
        let mut priorities: Vec<_> = weights.iter().copied().map(|weight| (weight, 0)).collect();
        let mut queue = Vec::with_capacity(weights.len());
        for leaf in 0..weights.len() {
            push(&mut queue, &priorities, leaf);
        }
        let mut parents = vec![0; 2 * weights.len()];
        while queue.len() > 1 {
            let a = pop(&mut queue, &priorities);
            let b = pop(&mut queue, &priorities);
            let parent = priorities.len();
            parents[a] = parent;
            parents[b] = parent;
            priorities.push((
                priorities[a].0 + priorities[b].0,
                1 + priorities[a].1.max(priorities[b].1),
            ));
            push(&mut queue, &priorities, parent);
        }
        let lengths: Vec<_> = (0..weights.len())
            .map(|mut node| {
                let mut depth = 0;
                while parents[node] != 0 {
                    depth += 1;
                    node = parents[node];
                }
                depth
            })
            .collect();
        if lengths.iter().all(|&depth| depth <= 17) {
            return lengths;
        }
        for weight in &mut weights {
            *weight = *weight / 2 + 1;
        }
    }
}

// Prefer shallow trees when two pending trees cover the same frequency.
fn push(heap: &mut Vec<usize>, priorities: &[(u32, u8)], item: usize) {
    let mut slot = heap.len();
    heap.push(item);
    while slot != 0 {
        let parent = (slot - 1) / 2;
        if priorities[item] >= priorities[heap[parent]] {
            break;
        }
        heap[slot] = heap[parent];
        slot = parent;
    }
    heap[slot] = item;
}

fn pop(heap: &mut Vec<usize>, priorities: &[(u32, u8)]) -> usize {
    let minimum = heap[0];
    let tail = heap.pop().unwrap();
    if heap.is_empty() {
        return minimum;
    }
    let mut slot = 0;
    while 2 * slot + 1 < heap.len() {
        let mut child = 2 * slot + 1;
        if child + 1 < heap.len() && priorities[heap[child + 1]] < priorities[heap[child]] {
            child += 1;
        }
        if priorities[tail] < priorities[heap[child]] {
            break;
        }
        heap[slot] = heap[child];
        slot = child;
    }
    heap[slot] = tail;
    minimum
}

fn move_to_front(recent: &mut [u8; 6], value: u8) -> usize {
    let position = recent.iter().position(|&table| table == value).unwrap();
    recent.copy_within(..position, 1);
    recent[0] = value;
    position
}
