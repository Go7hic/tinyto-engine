use super::{marker, Bits, Event, Scan, Table};
use std::ops::Range;

pub(super) struct ChromaScan {
    pub range: Range<usize>,
    pub sos_offset: usize,
    pub key: [u8; 4],
    pub component: usize,
    pub counts: [u32; 256],
    pub events: Vec<Event>,
    pub table: Table,
}

impl ChromaScan {
    pub fn move_to(&mut self, start: usize) {
        self.range = start..start + self.range.len();
    }

    fn bytes_before_stuffing(&self, table: &Table) -> Option<usize> {
        let mut count = 0;
        let mut bits = 0;
        for &symbol in self.table.symbols() {
            let length = table.codes[symbol as usize].1;
            if length == 0 {
                return None;
            }
            let frequency = self.counts[symbol as usize] as usize;
            count += frequency;
            bits += frequency * usize::from(length + symbol_extra_width(self.key[0] == 0, symbol));
        }
        // The scan selector is a single component. Raw events carry one bit.
        Some(10 + (bits + self.events.len() - count).div_ceil(8))
    }

    fn write(&self, original: &[u8], table: &Table, slot: usize, output: &mut Vec<u8>) {
        let at = self.range.start + self.sos_offset;
        let mut header: [u8; 10] = original[at..at + 10].try_into().unwrap();
        header[6] = if slot < 4 {
            (slot as u8) << 4
        } else {
            (slot - 4) as u8
        };
        output.extend_from_slice(&header);
        if std::ptr::eq(&self.table, table)
            || self.table.symbols().iter().all(|&symbol| {
                let symbol = symbol as usize;
                self.table.codes[symbol] == table.codes[symbol]
            })
        {
            output.extend_from_slice(&original[at + 10..self.range.end]);
            return;
        }
        let mut bits = Bits::new(output);
        for &event in &self.events {
            event.write(&mut bits, event.slot().map(|_| table));
        }
        bits.finish();
    }
}

pub(super) fn scan_key(scan: &Scan) -> [u8; 4] {
    [scan.first as u8, scan.last as u8, scan.high, scan.low]
}

pub(super) fn symbol_extra_width(dc: bool, symbol: u8) -> u8 {
    if dc || symbol & 15 != 0 {
        symbol & 15
    } else if symbol == 0xf0 {
        0
    } else {
        symbol >> 4
    }
}

pub(super) fn share_chroma_tables(
    original: Vec<u8>,
    scans: &[ChromaScan],
    free_tables: u8,
) -> Vec<u8> {
    let mut patches = Vec::new();
    let mut occupied_until = [0; 8];
    let mut saved = 0;
    for (index, left) in scans.iter().enumerate() {
        let Some(right) = scans[index + 1..]
            .iter()
            .find(|r| r.key == left.key && r.component != left.component)
        else {
            continue;
        };
        let slots = if left.key[0] == 0 { 0..4 } else { 4..8 };
        let Some(slot) = slots.into_iter().find(|&slot| {
            free_tables & (1 << slot) != 0 && occupied_until[slot] <= left.range.start
        }) else {
            continue;
        };
        let old_size = left.range.len() + right.range.len();
        let dht_id = (((slot / 4) << 4) | (slot % 4)) as u8;
        let mut dht = Vec::new();
        let mut existing = None;
        for (source, other) in [(left, right), (right, left)] {
            if let Some(other_bytes) = other.bytes_before_stuffing(&source.table) {
                let bytes = source.range.len() + other_bytes;
                if existing.is_none_or(|(_, best)| bytes < best) {
                    existing = Some((&source.table, bytes));
                }
            }
        }
        let merged;
        let table = if let Some((table, _)) = existing.filter(|&(_, bytes)| bytes + 12 <= old_size)
        {
            table.append(&mut dht, dht_id);
            table
        } else {
            let counts = std::array::from_fn(|i| left.counts[i] + right.counts[i]);
            merged = Table::build(&counts);
            merged.append(&mut dht, dht_id);
            if 4 + dht.len()
                + left.bytes_before_stuffing(&merged).unwrap()
                + right.bytes_before_stuffing(&merged).unwrap()
                >= old_size
            {
                continue;
            }
            &merged
        };
        let mut first = Vec::with_capacity(left.range.len());
        marker(&mut first, 0xc4, &dht);
        left.write(&original, table, slot, &mut first);
        let mut second = Vec::with_capacity(right.range.len());
        right.write(&original, table, slot, &mut second);
        let new_size = first.len() + second.len();
        if new_size < old_size {
            occupied_until[slot] = right.range.end;
            patches.push((left.range.clone(), first));
            patches.push((right.range.clone(), second));
            saved += old_size - new_size;
        }
    }
    if patches.is_empty() {
        return original;
    }
    patches.sort_unstable_by_key(|(range, _)| range.start);
    let mut output = Vec::with_capacity(original.len() - saved);
    let mut at = 0;
    for (range, bytes) in patches {
        output.extend_from_slice(&original[at..range.start]);
        output.extend_from_slice(&bytes);
        at = range.end;
    }
    output.extend_from_slice(&original[at..]);
    output
}
