use super::{file::Scan, transform::ZIGZAG, Jpeg};

pub(super) const MAX_EOB_RUN: u16 = 32767;
pub(super) const MAX_CORRECTION_BITS: u32 = 4096;

/// Size before entropy stuffing, with the Huffman lengths relaxed to an
/// unrestricted prefix tree. No event tape or canonical table is needed.
pub(super) fn small_scan_lower_bound(jpeg: &Jpeg<'_>, scan: &Scan) -> Option<usize> {
    debug_assert!(jpeg.is_progressive());
    let header = 8 + 2 * scan.selectors.len();
    if scan.first == 0 && scan.high == 0 {
        let mut counts = [[0; 12]; 4];
        let mut previous = [0; 4];
        let mut extra = 0;
        let grid = jpeg.grid(scan);
        for unit in 0..grid.columns * grid.rows {
            for sel in &scan.selectors {
                let component = &jpeg.components[sel.component];
                for at in grid.blocks(component, unit) {
                    let value = i32::from(component.blocks[at][0]) >> scan.low;
                    let delta = (value - previous[sel.component]).unsigned_abs();
                    previous[sel.component] = value;
                    let width = u32::BITS - delta.leading_zeros();
                    *counts[sel.dc].get_mut(width as usize)? += 1;
                    extra += width;
                }
            }
        }
        let mut table_bytes = 4;
        let mut bits = extra;
        for counts in &counts {
            let (symbols, cost) = prefix_cost(counts);
            if symbols != 0 {
                table_bytes += 17 + symbols;
                bits += cost;
            }
        }
        return Some(header + table_bytes + bits.div_ceil(8) as usize);
    }

    if scan.first == 0 || (scan.high != 0 && (scan.high != 1 || scan.low != 0)) {
        return None;
    }
    let component = &jpeg.components[scan.selectors[0].component];
    let band = scan.ac_band();
    let mut stats = AcCost::default();
    if scan.high == 0 {
        for (block, mask) in component.blocks_with_ac_masks() {
            let mut active = mask & band;
            let mut next = scan.first;
            while active != 0 {
                let position = active.trailing_zeros() as usize;
                active &= active - 1;
                let magnitude = block[ZIGZAG[position]].unsigned_abs() >> scan.low;
                if magnitude == 0 {
                    continue;
                }
                let width = u16::BITS - magnitude.leading_zeros();
                if width > 10 {
                    return None;
                }
                stats.flush();
                stats.coefficient(position - next, width);
                next = position + 1;
            }
            if next <= scan.last {
                stats.trailing(0);
            }
        }
    } else {
        for (block, mask) in component.blocks_with_ac_masks() {
            let known_and_new = mask & band;
            let mut active = known_and_new;
            let mut new = 0u64;
            while active != 0 {
                let position = active.trailing_zeros() as usize;
                active &= active - 1;
                new |= u64::from(block[ZIGZAG[position]].unsigned_abs() == 1) << position;
            }
            let known = known_and_new ^ new;
            stats.extra += known.count_ones();
            if new != 0 {
                stats.flush();
            }
            let mut next = scan.first;
            while new != 0 {
                let position = new.trailing_zeros() as usize;
                new &= new - 1;
                let span = ((1u64 << position) - 1) & (u64::MAX << next);
                let zeros = position - next - (known & span).count_ones() as usize;
                stats.coefficient(zeros, 1);
                next = position + 1;
            }
            if next <= scan.last {
                stats.trailing((known >> next).count_ones());
            }
        }
    }
    stats.flush();
    let (symbols, cost) = prefix_cost(&stats.counts);
    Some(header + 21 + symbols + (cost + stats.extra).div_ceil(8) as usize)
}

struct AcCost {
    counts: [u32; 256],
    extra: u32,
    eob_run: u16,
    corrections: u32,
}

impl Default for AcCost {
    fn default() -> Self {
        Self {
            counts: [0; 256],
            extra: 0,
            eob_run: 0,
            corrections: 0,
        }
    }
}

impl AcCost {
    fn coefficient(&mut self, zeros: usize, width: u32) {
        self.counts[0xf0] += (zeros / 16) as u32;
        self.counts[(zeros % 16) * 16 + width as usize] += 1;
        self.extra += width;
    }

    fn trailing(&mut self, corrections: u32) {
        self.eob_run += 1;
        self.corrections += corrections;
        if self.eob_run == MAX_EOB_RUN || self.corrections >= MAX_CORRECTION_BITS {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.eob_run != 0 {
            let width = self.eob_run.ilog2();
            self.counts[(width as usize) * 16] += 1;
            self.extra += width;
            self.eob_run = 0;
            self.corrections = 0;
        }
    }
}

pub(super) fn prefix_cost<const N: usize>(counts: &[u32; N]) -> (usize, u32) {
    let mut leaves = [0; N];
    let mut len = 0;
    for &count in counts {
        if count != 0 {
            leaves[len] = count;
            len += 1;
        }
    }
    leaves[..len].sort_unstable();

    // The all-ones code is reserved. Add one zero-weight leaf for it, then
    // merge the two sorted queues to obtain the minimum weighted depth.
    let mut dummy = true;
    let mut merged = [0; N];
    let (mut leaf, mut node) = (0, 0);
    let mut bits = 0;
    for end in 0..len {
        let mut take = || {
            if dummy {
                dummy = false;
                0
            } else if leaf < len && (node == end || leaves[leaf] <= merged[node]) {
                let value = leaves[leaf];
                leaf += 1;
                value
            } else {
                let value = merged[node];
                node += 1;
                value
            }
        };
        merged[end] = take() + take();
        bits += merged[end];
    }
    (len, bits)
}
