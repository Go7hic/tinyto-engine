//! AV1 superblock delta quantizers.

use super::{
    range::{RangeReader, RangeWriter},
    GreenPlane, SUPERBLOCK,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

pub(super) const SHIFT: u32 = 3;
const STEP: i32 = 1 << SHIFT;
const DELTA_CDF: [u16; 5] = [28160, 32120, 32677, 32768, 0];

pub(super) struct SuperblockQuantizers {
    targets: Vec<u8>,
    cursor: usize,
    current: u8,
    pending: Option<i32>,
    cdf: [u16; 5],
}

impl SuperblockQuantizers {
    pub(super) fn new(green: &GreenPlane, base: u8, strength: u8) -> Self {
        let cols = green.width.div_ceil(SUPERBLOCK);
        let rows = green.height.div_ceil(SUPERBLOCK);
        let total = cols * rows;
        let weight_at = |idx: usize| {
            let x = (idx % cols) * SUPERBLOCK;
            let y = (idx / cols) * SUPERBLOCK;
            texture_weight(green, x, y)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let weights: Vec<f32> = if total >= 16 {
            (0..total).into_par_iter().map(weight_at).collect()
        } else {
            (0..total).map(weight_at).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let weights: Vec<f32> = (0..total).map(weight_at).collect();
        let mean = weights.iter().sum::<f32>() / weights.len() as f32;
        let base_index = i32::from(base);
        let lower = (1 - base_index) / STEP;
        let upper = (255 - base_index) / STEP;
        let targets: Vec<u8> = weights
            .into_iter()
            .map(|weight| {
                let shift = ((weight - mean) * strength as f32 / STEP as f32).round() as i32;
                (base_index + STEP * shift.clamp(-6, 6).clamp(lower, upper)) as u8
            })
            .collect();
        Self {
            targets,
            cursor: 0,
            current: base,
            pending: None,
            cdf: DELTA_CDF,
        }
    }

    pub(super) fn target(&self, index: usize) -> u8 {
        self.targets[index]
    }

    pub(super) fn advance(&mut self) -> u8 {
        debug_assert!(self.pending.is_none());
        let target = self.targets[self.cursor];
        self.cursor += 1;
        self.pending = Some((i32::from(target) - i32::from(self.current)) / STEP);
        self.current = target;
        target
    }

    pub(super) fn write_delta(&mut self, writer: &mut RangeWriter) {
        let Some(delta) = self.pending.take() else {
            return;
        };
        let magnitude = delta.unsigned_abs();
        writer.symbol(magnitude.min(3) as usize, &mut self.cdf);
        if magnitude >= 3 {
            let bits = (magnitude - 1).ilog2();
            writer.literal(bits - 1, 3);
            writer.literal(magnitude - 1 - (1 << bits), bits as usize);
        }
        if magnitude != 0 {
            writer.bit(delta < 0);
        }
    }
}

#[derive(Clone)]
pub(super) struct DeltaReader {
    current: u8,
    shift: u32,
    cdf: [u16; 5],
}

impl DeltaReader {
    pub(super) fn new(current: u8, shift: u32) -> Self {
        Self {
            current,
            shift,
            cdf: DELTA_CDF,
        }
    }

    pub(super) fn read_superblock(&mut self, reader: &mut RangeReader<'_>) -> u8 {
        let symbol = reader.symbol(&mut self.cdf);
        let magnitude = if symbol == 3 {
            let bits = reader.literal(3) as usize + 1;
            (1 << bits) + 1 + reader.literal(bits) as i32
        } else {
            symbol as i32
        };
        let delta = magnitude << self.shift;
        let signed = if magnitude != 0 && reader.bit() {
            -delta
        } else {
            delta
        };
        self.current = (i32::from(self.current) + signed).clamp(1, 255) as u8;
        self.current
    }
}

fn texture_weight(green: &GreenPlane, x: usize, y: usize) -> f32 {
    let mut curvature = 0i32;
    let mut count = 0i32;
    let stride = green.stride;
    let data = &green.data;
    let y_end = (y + SUPERBLOCK).min(green.height);
    let x_end = (x + SUPERBLOCK).min(green.width);
    for row in (y..y_end).step_by(4) {
        let r_cur = row * stride;
        let r_up = row.saturating_sub(1) * stride;
        let r_dn = (row + 1) * stride;
        for col in (x..x_end).step_by(4) {
            let c_l = col.saturating_sub(1);
            let center = 2 * i32::from(data[r_cur + col]);
            curvature += (center - i32::from(data[r_cur + c_l]) - i32::from(data[r_cur + col + 1])).abs()
                + (center - i32::from(data[r_up + col]) - i32::from(data[r_dn + col])).abs();
            count += 1;
        }
    }
    (1.0 + curvature as f32 / count as f32).log2()
}
