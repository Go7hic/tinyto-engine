//! Spatial ALT_Q segments for intra pictures.

use super::{
    range::{RangeReader, RangeWriter},
    Bits, Block, GreenPlane, PhotoRefinement, SegmentActivity, MIN_BLOCK,
};
use crate::{sequence::Bits as HeaderBits, DecodeError, WriteError};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

const COUNT: usize = 7;
const ID_CDF: [[u16; 9]; 3] = [
    [5622, 7893, 16093, 18233, 27809, 28373, 32533, 32768, 0],
    [14274, 18230, 22557, 24935, 29980, 30851, 32344, 32768, 0],
    [27527, 28487, 28723, 28890, 32397, 32647, 32679, 32768, 0],
];

pub(super) struct Segments {
    width: usize,
    weights: Vec<f32>,
    mean: f32,
    strength: f32,
    spacing: f32,
    base: u8,
    deltas: [i16; COUNT],
    ids: [[u16; 9]; 3],
}

impl Segments {
    pub(super) fn new(green: &GreenPlane, base: u8, options: PhotoRefinement) -> Self {
        let spacing = i32::from(options.q_step.get());
        let width = green.width.div_ceil(MIN_BLOCK);
        let height = green.height.div_ceil(MIN_BLOCK);
        let mut weights = vec![0.0f32; width * height];
        let fill_row = |(by, row): (usize, &mut [f32])| {
            let y = by * MIN_BLOCK;
            for (bx, slot) in row.iter_mut().enumerate() {
                *slot = activity(green, bx * MIN_BLOCK, y, options.activity);
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if height >= 16 {
            weights
                .par_chunks_exact_mut(width)
                .enumerate()
                .for_each(fill_row);
        } else {
            weights
                .chunks_exact_mut(width)
                .enumerate()
                .for_each(fill_row);
        }
        #[cfg(target_arch = "wasm32")]
        weights
            .chunks_exact_mut(width)
            .enumerate()
            .for_each(fill_row);
        let mean = weights.iter().sum::<f32>() / weights.len() as f32;
        let index = i32::from(base);
        let deltas = std::array::from_fn(|id| {
            ((index + (id as i32 - 3) * spacing).clamp(1, 255) - index) as i16
        });
        Self {
            width,
            weights,
            mean,
            strength: f32::from(options.strength),
            spacing: spacing as f32,
            base,
            deltas,
            ids: ID_CDF,
        }
    }

    pub(super) fn choose(&self, block: &Block<'_>) -> u8 {
        let first = block.y / MIN_BLOCK * self.width + block.x / MIN_BLOCK;
        let cols = block.width.div_ceil(MIN_BLOCK);
        let rows = block.height.div_ceil(MIN_BLOCK);
        let mut sum = 0.0;
        for row in 0..rows {
            let start = first + row * self.width;
            sum += self.weights[start..start + cols].iter().sum::<f32>();
        }
        let average = sum / (cols * rows) as f32;
        ((3.0 + (average - self.mean) * self.strength / self.spacing)
            .round()
            .clamp(0.0, 6.0)) as u8
    }

    pub(super) fn qindex(&self, segment: u8) -> u8 {
        (i16::from(self.base) + self.deltas[usize::from(segment)]) as u8
    }

    pub(super) fn write_header_features(bits: &mut Bits, base: u8, options: PhotoRefinement) {
        let spacing = i32::from(options.q_step.get());
        let index = i32::from(base);
        for id in 0..COUNT {
            let delta = ((index + (id as i32 - 3) * spacing).clamp(1, 255) - index) as i16;
            bits.write(1, 1); // SEG_LVL_ALT_Q.
            bits.write(u32::from(delta as u16 & 511), 9);
            bits.write(0, 7); // Remaining features disabled.
        }
        bits.write(0, 8); // Eighth segment unused.
    }

    pub(super) fn write_id(
        &mut self,
        writer: &mut RangeWriter,
        neighbors: [Option<u8>; 3],
        segment: u8,
        skip: bool,
    ) -> u8 {
        let (prediction, context) = segment_context(neighbors);
        // Skip blocks inherit the prediction and carry no segment symbol.
        if skip {
            return prediction;
        }
        let [pred, id] = [usize::from(prediction), usize::from(segment)];
        // AV1's negative interleave places the nearest IDs first.
        let interleaved = 2 * pred.abs_diff(id) - usize::from(id > pred);
        let nearby = 2 * pred.min(COUNT - pred - 1);
        let code = if interleaved <= nearby {
            interleaved
        } else if 2 * pred < COUNT {
            id
        } else {
            COUNT - 1 - id
        };
        writer.symbol(code, &mut self.ids[context]);
        segment
    }
}

fn segment_context([above_left, above, left]: [Option<u8>; 3]) -> (u8, usize) {
    let prediction = match (above, left) {
        (Some(_), Some(side)) if above_left != above => side,
        (Some(top), _) => top,
        (None, side) => side.unwrap_or(0),
    };
    let context = if above_left.is_none() {
        0
    } else if above_left == above && above_left == left {
        2
    } else if above_left == above || above_left == left || above == left {
        1
    } else {
        0
    };
    (prediction, context)
}

#[derive(Clone)]
pub(super) struct SegmentReader {
    indices: [u8; 8],
    count: usize,
    ids: [[u16; 9]; 3],
}

impl SegmentReader {
    pub(super) fn read_features(bits: &mut HeaderBits<'_>, base: u8) -> Result<Self, WriteError> {
        let mut indices = [base; 8];
        let mut count = 1;
        for (id, index) in indices.iter_mut().enumerate() {
            if bits.flag()? {
                let delta = bits.signed(9)?;
                *index = (i32::from(base) + delta).clamp(0, 255) as u8;
                if *index == 0 {
                    return Err(WriteError::UnsupportedSequence);
                }
                count = id + 1;
            }
            if bits.get(7)? != 0 {
                return Err(WriteError::UnsupportedSequence);
            }
        }
        Ok(Self {
            indices,
            count,
            ids: ID_CDF,
        })
    }

    pub(super) fn read_id(
        &mut self,
        reader: &mut RangeReader<'_>,
        neighbors: [Option<u8>; 3],
        skip: bool,
    ) -> Result<(u8, u8), DecodeError> {
        let (prediction, context) = segment_context(neighbors);
        let prediction = usize::from(prediction);
        let id = if skip {
            prediction
        } else {
            let code = reader.symbol(&mut self.ids[context]);
            if code >= self.count {
                return Err(DecodeError::Bitstream);
            }
            let nearby = 2 * prediction.min(self.count - 1 - prediction);
            if code <= nearby {
                if code % 2 == 0 {
                    prediction - code / 2
                } else {
                    prediction + code.div_ceil(2)
                }
            } else if 2 * prediction < self.count {
                code
            } else {
                self.count - 1 - code
            }
        };
        Ok((id as u8, self.indices[id]))
    }
}

fn activity(green: &GreenPlane, x: usize, y: usize, metric: SegmentActivity) -> f32 {
    let stride = green.stride;
    let data = &green.data;
    let width = MIN_BLOCK.min(green.width - x);
    let height = MIN_BLOCK.min(green.height - y);
    let n = width.div_ceil(2) * height.div_ceil(2);
    match metric {
        SegmentActivity::Curvature => {
            let mut curve = 0i32;
            for py in (y..y + height).step_by(2) {
                let r_cur = py * stride;
                let r_up = py.saturating_sub(1) * stride;
                let r_dn = (py + 1) * stride;
                for px in (x..x + width).step_by(2) {
                    let c_l = px.saturating_sub(1);
                    let center = 2 * i32::from(data[r_cur + px]);
                    let horizontal =
                        center - i32::from(data[r_cur + c_l]) - i32::from(data[r_cur + px + 1]);
                    let vertical =
                        center - i32::from(data[r_up + px]) - i32::from(data[r_dn + px]);
                    curve += horizontal.abs() + vertical.abs();
                }
            }
            (1.0 + curve as f32 / n as f32).log2()
        }
        SegmentActivity::Variance => {
            let mut sum = 0i32;
            let mut squares = 0i32;
            for py in (y..y + height).step_by(2) {
                let row = py * stride;
                for px in (x..x + width).step_by(2) {
                    let value = i32::from(data[row + px]);
                    sum += value;
                    squares += value * value;
                }
            }
            let n = n as i32;
            0.5 * (1.0 + (squares * n - sum * sum) as f32 / (n * n) as f32).log2()
        }
    }
}
