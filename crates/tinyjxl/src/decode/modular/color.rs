//! Shape tracking and inverse operations for still Modular transform chains.

use super::{Bits, DecodeError, Result};
use crate::squeeze::Axis;

const MAX_TRANSFORMS: usize = 32;
const MAX_PALETTE_ENTRIES: usize = 2048;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PlaneShape {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) shift: i8,
}

impl PlaneShape {
    pub(super) fn pixels(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            shift: 0,
        }
    }

    pub(super) fn len(self) -> usize {
        self.width * self.height
    }
}

#[derive(Clone, Copy)]
enum Operation {
    Rct {
        first: usize,
        kind: u32,
    },
    Palette {
        first: usize,
        channels: usize,
        colors: usize,
    },
}

pub(super) enum Transform {
    Color(ColorPlan),
    Squeeze(Vec<Axis>),
}

pub(super) struct ColorPlan {
    operations: Vec<Operation>,
    pub(super) shapes: Vec<PlaneShape>,
}

impl Transform {
    pub(super) fn read(bits: &mut Bits<'_>, shapes: &[PlaneShape], xyb: bool) -> Result<Self> {
        let count = bits.u32([(0, 0), (1, 0), (2, 4), (18, 8)])? as usize;
        if count > MAX_TRANSFORMS {
            return Err(DecodeError::Unsupported);
        }
        let mut plan = ColorPlan {
            operations: Vec::with_capacity(count),
            shapes: shapes.to_vec(),
        };
        for index in 0..count {
            let kind = bits.take(2)?;
            if kind == 2 {
                let supported = if xyb {
                    count == 1
                } else {
                    count == 2
                        && index == 1
                        && matches!(
                            plan.operations.as_slice(),
                            [Operation::Rct { first: 0, kind: 6 }]
                        )
                };
                if !supported {
                    return Err(DecodeError::Unsupported);
                }
                return Ok(Self::Squeeze(read_squeeze(bits)?));
            }
            if xyb {
                return Err(DecodeError::Unsupported);
            }
            let first = bits.u32([(0, 3), (8, 6), (72, 10), (1096, 13)])? as usize;
            let operation = match kind {
                0 => {
                    let kind = bits.u32([(6, 0), (0, 2), (2, 4), (10, 6)])?;
                    if kind >= 42 {
                        return Err(DecodeError::Invalid);
                    }
                    plan.equal_planes(first, 3)?;
                    Operation::Rct { first, kind }
                }
                1 => {
                    let channels = bits.u32([(1, 0), (3, 0), (4, 0), (1, 13)])? as usize;
                    plan.equal_planes(first, channels)?;
                    let colors = bits.u32([(0, 8), (256, 10), (1280, 12), (5376, 16)])? as usize;
                    let deltas = bits.u32([(0, 0), (1, 8), (257, 10), (1281, 16)])?;
                    let predictor = bits.take(4)?;
                    if colors > MAX_PALETTE_ENTRIES || deltas != 0 || predictor != 0 {
                        return Err(DecodeError::Unsupported);
                    }
                    plan.shapes.drain(first + 1..first + channels);
                    plan.shapes.insert(
                        0,
                        PlaneShape {
                            width: colors,
                            height: channels,
                            shift: -1,
                        },
                    );
                    Operation::Palette {
                        first,
                        channels,
                        colors,
                    }
                }
                _ => return Err(DecodeError::Invalid),
            };
            plan.operations.push(operation);
        }
        if xyb {
            return Err(DecodeError::Unsupported);
        }
        Ok(Self::Color(plan))
    }

    pub(super) fn color(self) -> Result<ColorPlan> {
        match self {
            Self::Color(plan) => Ok(plan),
            Self::Squeeze(_) => Err(DecodeError::Unsupported),
        }
    }
}

impl ColorPlan {
    fn equal_planes(&self, first: usize, channels: usize) -> Result<()> {
        let planes = self
            .shapes
            .get(first..first + channels)
            .ok_or(DecodeError::Invalid)?;
        if planes.is_empty() || planes.iter().any(|shape| *shape != planes[0]) {
            return Err(DecodeError::Invalid);
        }
        Ok(())
    }

    pub(super) fn metadata(&self) -> &[PlaneShape] {
        let count = self
            .shapes
            .iter()
            .take_while(|shape| shape.shift < 0)
            .count();
        &self.shapes[..count]
    }

    pub(super) fn undo(&self, planes: &mut Vec<Vec<i16>>) -> Result<()> {
        for operation in self.operations.iter().rev() {
            match *operation {
                Operation::Rct { first, kind } if kind != 0 => {
                    undo_rct(&mut planes[first..first + 3], kind)?;
                }
                Operation::Rct { .. } => {}
                Operation::Palette {
                    first,
                    channels,
                    colors,
                } => {
                    let table = planes.remove(0);
                    let indices = planes.remove(first);
                    let mut expanded = Vec::with_capacity(channels);
                    for channel in 0..channels {
                        let mut component = Vec::new();
                        component
                            .try_reserve_exact(indices.len())
                            .map_err(|_| DecodeError::Allocation)?;
                        let table = &table[channel * colors..][..colors];
                        for &index in &indices {
                            component.push(palette_sample(table, index, channel, channels)?);
                        }
                        expanded.push(component);
                    }
                    planes.splice(first..first, expanded);
                }
            }
        }
        Ok(())
    }
}

fn palette_sample(table: &[i16], index: i16, channel: usize, channels: usize) -> Result<i16> {
    let index = usize::try_from(index).map_err(|_| DecodeError::Unsupported)?;
    if let Some(&value) = table.get(index) {
        return Ok(value);
    }
    if channels == 1 {
        return Err(DecodeError::Invalid);
    }
    if channel >= 3 {
        return Ok(0);
    }
    let index = index - table.len();
    if index < 64 {
        Ok((((index >> (2 * channel)) & 3) * 255 / 4 + 32) as i16)
    } else {
        Ok((((index - 64) / 5usize.pow(channel as u32)) % 5 * 255 / 4) as i16)
    }
}

pub(super) fn undo_rct(group: &mut [Vec<i16>], kind: u32) -> Result<()> {
    for at in 0..group[0].len() {
        let input = [group[0][at], group[1][at], group[2][at]].map(i32::from);
        for (plane, value) in group.iter_mut().zip(inverse_rct(kind, input)) {
            plane[at] = i16::try_from(value).map_err(|_| DecodeError::Invalid)?;
        }
    }
    Ok(())
}

fn inverse_rct(kind: u32, [a, b, c]: [i32; 3]) -> [i32; 3] {
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [0, 2, 1],
        [1, 0, 2],
        [2, 1, 0],
    ];
    let lifting = kind % 7;
    let values = if lifting == 6 {
        let middle = a - (c >> 1);
        let blue = middle - (b >> 1);
        [blue + b, middle + c, blue]
    } else {
        let third = c + a * (lifting & 1) as i32;
        let second = b + match lifting / 2 {
            1 => a,
            2 => (a + third) >> 1,
            _ => 0,
        };
        [a, second, third]
    };
    let mut rgb = [0; 3];
    for (index, sample) in PERMUTATIONS[(kind / 7) as usize].into_iter().zip(values) {
        rgb[index] = sample;
    }
    rgb
}

fn read_squeeze(bits: &mut Bits<'_>) -> Result<Vec<Axis>> {
    bits.expect(2, 1)?; // Explicit list.
    let count = bits.take(4)? as usize + 1;
    if count > 12 {
        return Err(DecodeError::Unsupported);
    }
    let mut axes = Vec::with_capacity(count);
    for _ in 0..count {
        axes.push(if bits.take(1)? == 0 {
            Axis::Vertical
        } else {
            Axis::Horizontal
        });
        bits.expect(1, 1)?; // Insert detail planes in place.
        bits.expect(5, 0)?; // Start at the first channel.
        bits.expect(2, 2)?; // Three channels.
    }
    Ok(axes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tinyimg_entropy::BitWriter;

    #[test]
    fn stacked_palettes_restore_channel_order() {
        let mut code = BitWriter::default();
        code.put(2, 2);
        code.put(0, 4); // Two transforms.
        for (first, channels_selector) in [(0, 1), (2, 0)] {
            code.put(1, 2); // Palette.
            code.put(0, 2);
            code.put(first, 3);
            code.put(channels_selector, 2);
            code.put(0, 2);
            code.put(2, 8); // Two explicit colors.
            code.put(0, 6); // No deltas or delta predictor.
        }
        code.align();
        let shapes = [PlaneShape::pixels(2, 1); 4];
        let plan = Transform::read(&mut Bits::new(&code.output), &shapes, false)
            .unwrap()
            .color()
            .unwrap();
        assert_eq!(plan.metadata().len(), 2);
        let mut stored = vec![
            vec![0, 255],
            vec![10, 11, 20, 21, 30, 31],
            vec![0, 1],
            vec![1, 0],
        ];
        plan.undo(&mut stored).unwrap();
        assert_eq!(
            stored,
            [vec![10, 11], vec![20, 21], vec![30, 31], vec![255, 0]]
        );
    }
}
