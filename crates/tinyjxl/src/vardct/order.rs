use super::transform::{Block, Kind, Tables};
use super::{ans, photo, BitWriter, BAND_COUNT};

pub(crate) const PERMUTATION_CONTEXTS: usize = 8;
pub(crate) const KINDS: [Kind; 3] = [Kind::Dct8, Kind::Dct16, Kind::Dct32];

pub(crate) struct Orders([[Vec<usize>; BAND_COUNT]; 3]);

impl Orders {
    pub(crate) fn natural(tables: &Tables) -> Self {
        Self(KINDS.map(|kind| std::array::from_fn(|_| tables.order(kind).to_vec())))
    }

    pub(crate) fn order(&self, kind: Kind, channel: usize) -> &[usize] {
        &self.0[kind as usize][channel]
    }

    pub(super) fn train(
        tables: &Tables,
        blocks: &[Block],
        offsets: &[usize],
        spectra: &[i16],
    ) -> Option<Self> {
        let mut orders = Self::natural(tables);
        let mut changed = false;
        for kind in KINDS {
            let size = kind.side().pow(2);
            let skip = kind.cells().pow(2);
            let mut visits = 0;
            let mut counts: [Vec<u32>; BAND_COUNT] = std::array::from_fn(|_| vec![0; size]);
            for (index, block) in blocks.iter().enumerate() {
                if block.kind != kind {
                    continue;
                }
                visits += 1;
                let base = 3 * offsets[index];
                for (c, counts) in counts.iter_mut().enumerate() {
                    let plane = &spectra[base + c * size..base + (c + 1) * size];
                    for (slot, &coefficient) in counts.iter_mut().zip(plane) {
                        *slot += u32::from(coefficient != 0);
                    }
                }
            }
            if visits < 32 {
                continue;
            }
            let min_count = (visits / 96).max(2);
            for (order, counts) in orders.0[kind as usize].iter_mut().zip(&counts) {
                // Keep sparse tail coefficients in natural order so the Lehmer code stays compact.
                order[skip..].sort_by_key(|&position| {
                    let c = counts[position];
                    std::cmp::Reverse(if c >= min_count { c } else { 0 })
                });
                changed |= order.as_slice() != tables.order(kind);
            }
        }
        changed.then_some(orders)
    }

    pub(super) fn write(&self, out: &mut BitWriter, tables: &Tables) {
        let mut mask = 0;
        let mut values = Vec::new();
        for kind in KINDS {
            let natural = tables.order(kind);
            let channels = &self.0[kind as usize];
            if channels.iter().all(|channel| channel.as_slice() == natural) {
                continue;
            }
            mask |= order_bit(kind);
            let skip = kind.cells().pow(2);
            for order in channels {
                permutation(natural, order, skip, &mut values);
            }
        }
        if mask == 0 {
            out.put(2, 2); // All natural scans.
            return;
        }
        out.put(3, 2);
        out.put(mask, 13);
        let model = photo::Histogram::from_values(&values);
        photo::config(
            out,
            &[0; PERMUTATION_CONTEXTS],
            std::slice::from_ref(&model),
            false,
        );
        let mut encoder = ans::Encoder::new();
        for value in values.into_iter().rev() {
            let (symbol, extra, bits) = model.uint.token(usize::from(value));
            encoder.push(&model.ans, symbol, extra, bits);
        }
        encoder.finish(out);
    }
}

pub(crate) fn order_bit(kind: Kind) -> u16 {
    1 << match kind {
        Kind::Dct8 => 0,
        Kind::Dct16 => 2,
        Kind::Dct32 => 3,
    }
}

pub(crate) fn permutation_context(value: usize) -> usize {
    value
        .checked_ilog2()
        .map_or(0, |log| (log as usize + 1).min(PERMUTATION_CONTEXTS - 1))
}

fn permutation(natural: &[usize], order: &[usize], skip: usize, values: &mut Vec<u16>) {
    let mut remaining = natural[skip..].to_vec();
    let mut code = Vec::with_capacity(remaining.len());
    for &coefficient in &order[skip..] {
        let index = remaining
            .iter()
            .position(|&value| value == coefficient)
            .unwrap();
        remaining.remove(index);
        code.push(index as u16);
    }
    while code.last() == Some(&0) {
        code.pop();
    }
    values.push(code.len() as u16);
    values.extend(code);
}
