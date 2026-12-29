mod color;

use super::entropy::{self, Coding, Symbols};
use super::patches::{Patch, Reference, References};
use super::{Bits, DecodeError, Layout, Result};
use crate::squeeze::{Axis, Shape, MAX_STEP};
use crate::vardct::{matrix::from_half, DC_SCALE};
use crate::{weighted, xyb};
use color::{ColorPlan, PlaneShape, Transform};

const MAX_TREE_NODES: usize = 4095;
const MAX_TREE_DEPTH: u8 = 32;

enum Node {
    Split {
        property: u8,
        threshold: i32,
        left: usize,
    },
    Leaf {
        predictor: u8,
        context: usize,
        multiplier: i32,
        offset: i32,
    },
}

struct Tree {
    nodes: Vec<Node>,
    weighted: bool,
    scaled: bool,
    references_planes: bool,
}

pub(super) struct PlaneCoding {
    tree: Tree,
    coding: Coding,
}

impl PlaneCoding {
    pub(super) fn read(bits: &mut Bits<'_>) -> Result<Self> {
        let (tree, leaves) = Tree::read(bits)?;
        Ok(Self {
            tree,
            coding: Coding::read(bits, leaves)?,
        })
    }

    fn read_global(bits: &mut Bits<'_>) -> Result<Option<Self>> {
        if bits.take(1)? != 0 {
            Ok(Some(Self::read(bits)?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn planes(
        global: Option<&Self>,
        bits: &mut Bits<'_>,
        shapes: &[(usize, usize, u8)],
        stream: usize,
    ) -> Result<Vec<Vec<i16>>> {
        let shapes: Vec<_> = shapes
            .iter()
            .map(|&(width, height, shift)| PlaneShape {
                width,
                height,
                shift: shift as i8,
            })
            .collect();
        let header = GroupHeader::read(bits, &shapes, false)?;
        let plan = header.transform.color()?;
        let local = (!header.shared).then(|| Self::read(bits)).transpose()?;
        let coding = local.as_ref().or(global).ok_or(DecodeError::Invalid)?;
        let mut planes = coding.decode_planes(bits, &plan.shapes, stream)?;
        plan.undo(&mut planes)?;
        Ok(planes)
    }

    pub(super) fn global_alpha(global: Option<&Self>, bits: &mut Bits<'_>) -> Result<Vec<i16>> {
        let (plan, mut planes, _) = read_global_color(bits, global, &[PlaneShape::pixels(1, 1)])?;
        match plan.metadata().len() {
            0 => Ok(Vec::new()),
            1 if plan.metadata()[0].height == 1 && plan.metadata()[0].width != 0 => {
                Ok(planes.remove(0))
            }
            _ => Err(DecodeError::Unsupported),
        }
    }

    fn decode_planes(
        &self,
        bits: &mut Bits<'_>,
        shapes: &[PlaneShape],
        stream: usize,
    ) -> Result<Vec<Vec<i16>>> {
        let count = shapes.iter().map(|shape| shape.len()).sum();
        let stride = shapes.iter().map(|shape| shape.width).max().unwrap_or(0);
        let mut symbols = Symbols::new(*bits, &self.coding, stride, count)?;
        let mut planes: Vec<Vec<i16>> = Vec::with_capacity(shapes.len());
        for (channel, &shape) in shapes.iter().enumerate() {
            if shape.len() == 0 {
                planes.push(Vec::new());
                continue;
            }
            let previous: Vec<_> = planes
                .iter()
                .zip(shapes)
                .filter(|(_, prior)| **prior == shape)
                .map(|(plane, _)| plane.as_slice())
                .collect();
            planes.push(read_plane(
                &mut symbols,
                &self.tree,
                shape.width,
                shape.height,
                channel,
                stream,
                &previous,
            )?);
        }
        *bits = symbols.complete_exact()?;
        Ok(planes)
    }
}

struct GroupHeader {
    shared: bool,
    transform: Transform,
}

impl GroupHeader {
    fn read(bits: &mut Bits<'_>, shapes: &[PlaneShape], xyb: bool) -> Result<Self> {
        let shared = bits.take(1)? != 0;
        bits.expect(1, 1)?; // Default weighted predictor.
        let transform = Transform::read(bits, shapes, xyb)?;
        Ok(Self { shared, transform })
    }
}

fn read_global_color(
    bits: &mut Bits<'_>,
    global: Option<&PlaneCoding>,
    shapes: &[PlaneShape],
) -> Result<(ColorPlan, Vec<Vec<i16>>, bool)> {
    let header = GroupHeader::read(bits, shapes, false)?;
    let plan = header.transform.color()?;
    let empty = plan.metadata().iter().all(|shape| shape.len() == 0);
    let payload = bits.position.div_ceil(8) < bits.bytes.len();
    let local = (!header.shared && (!empty || payload))
        .then(|| PlaneCoding::read(bits))
        .transpose()?;
    let coding = if header.shared {
        global
    } else {
        local.as_ref()
    };
    if empty {
        // Some writers emit a tree and terminal ANS state for an empty group.
        if payload {
            let coding = &coding.ok_or(DecodeError::Invalid)?.coding;
            *bits = Symbols::new(*bits, coding, 0, 0)?.complete_exact()?;
        }
        bits.finish()?;
        let scaled = coding.or(global).is_some_and(|coding| coding.tree.scaled);
        let planes = vec![Vec::new(); plan.metadata().len()];
        return Ok((plan, planes, scaled));
    }
    let coding = coding.ok_or(DecodeError::Invalid)?;
    let planes = coding.decode_planes(bits, plan.metadata(), 0)?;
    bits.finish()?;
    Ok((plan, planes, coding.tree.scaled))
}

impl Tree {
    fn read(bits: &mut Bits<'_>) -> Result<(Self, usize)> {
        let coding = Coding::read(bits, 6)?;
        if coding.has_copy() {
            return Err(DecodeError::Unsupported);
        }
        let mut state = coding.start(bits)?;
        let mut depth = vec![0u8];
        let mut nodes = Vec::new();
        let mut leaves = 0;
        let mut weighted = false;
        let mut scaled = false;
        let mut references_planes = false;
        while nodes.len() < depth.len() {
            let kind = coding.value(bits, &mut state, 1)?;
            let node = if kind == 0 {
                let predictor = coding.value(bits, &mut state, 2)?;
                let offset = entropy::signed(coding.value(bits, &mut state, 3)?);
                let exponent = coding.value(bits, &mut state, 4)?;
                let multiplier = coding.value(bits, &mut state, 5)?;
                if predictor > 13
                    || exponent > MAX_STEP.ilog2()
                    || multiplier >= u32::from(MAX_STEP)
                {
                    return Err(DecodeError::Unsupported);
                }
                let multiplier = (multiplier + 1) << exponent;
                if multiplier > u32::from(MAX_STEP) {
                    return Err(DecodeError::Unsupported);
                }
                scaled |= multiplier != 1;
                weighted |= predictor == 6;
                let context = leaves;
                leaves += 1;
                Node::Leaf {
                    predictor: predictor as u8,
                    context,
                    multiplier: multiplier as i32,
                    offset,
                }
            } else {
                let property = kind - 1;
                if property > 31 {
                    return Err(DecodeError::Unsupported);
                }
                let next_depth = depth[nodes.len()] + 1;
                if depth.len() + 2 > MAX_TREE_NODES || next_depth > MAX_TREE_DEPTH {
                    return Err(DecodeError::Invalid);
                }
                let threshold = entropy::signed(coding.value(bits, &mut state, 0)?);
                let left = depth.len();
                depth.extend([next_depth; 2]);
                weighted |= property == 15;
                references_planes |= property >= 16;
                Node::Split {
                    property: property as u8,
                    threshold,
                    left,
                }
            };
            nodes.push(node);
        }
        coding.finish(state)?;
        Ok((
            Self {
                nodes,
                weighted,
                scaled,
                references_planes,
            },
            leaves,
        ))
    }

    fn context(&self, property_value: impl Fn(u8) -> Result<i32>) -> Result<(u8, usize, i32, i32)> {
        let mut index = 0;
        loop {
            match self.nodes[index] {
                Node::Split {
                    property,
                    threshold,
                    left,
                } => index = left + usize::from(property_value(property)? <= threshold),
                Node::Leaf {
                    predictor,
                    context,
                    multiplier,
                    offset,
                } => {
                    return Ok((predictor, context, multiplier, offset));
                }
            }
        }
    }
}

fn global(bits: &mut Bits<'_>, layout: Layout) -> Result<Option<PlaneCoding>> {
    bits.expect(1, u32::from(!layout.xyb))?;
    if layout.xyb {
        for weight in xyb::DC_WEIGHTS {
            bits.expect(16, u32::from(weight))?;
        }
    }
    PlaneCoding::read_global(bits)
}

pub(super) fn read_reference(source: &[u8], layout: Layout) -> Result<Reference> {
    let mut bits = Bits::new(source);
    let mut scales = DC_SCALE;
    if bits.take(1)? == 0 {
        for scale in &mut scales {
            *scale = from_half(bits.take(16)? as u16) / 128.0;
            if !(1.0e-6..=1.0).contains(scale) {
                return Err(DecodeError::Invalid);
            }
        }
    }
    let global = PlaneCoding::read_global(&mut bits)?;
    let shapes = [(layout.width, layout.height, 0); 4];
    let planes = PlaneCoding::planes(global.as_ref(), &mut bits, &shapes[..layout.channels], 0)?;
    bits.finish()?;
    let count = layout.width * layout.height;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(count)
        .map_err(|_| DecodeError::Allocation)?;
    for i in 0..count {
        let [a, b, c] = [planes[0][i], planes[1][i], planes[2][i]].map(f32::from);
        let color = if layout.xyb {
            [b * scales[0], a * scales[1], (c + a) * scales[2]]
        } else {
            [a, b, c]
        };
        pixels.push(color);
    }
    Ok(Reference {
        width: layout.width,
        height: layout.height,
        pixels,
    })
}

struct Output<'a> {
    samples: &'a mut [u8],
    patch_base: Option<Vec<[f32; 3]>>,
}

pub(super) fn read(
    layout: Layout,
    streams: &[&[u8]],
    references: &References,
    samples: &mut [u8],
) -> Result<()> {
    let mut bits = Bits::new(streams[0]);
    let patches = if layout.patches {
        if layout.xyb || layout.upsampling != 1 {
            return Err(DecodeError::Unsupported);
        }
        Patch::read(&mut bits, layout, references)?
    } else {
        Vec::new()
    };
    let patch_base = if patches.is_empty() {
        None
    } else {
        let count = layout.width * layout.height;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(count)
            .map_err(|_| DecodeError::Allocation)?;
        pixels.resize(count, [0.0; 3]);
        Some(pixels)
    };
    let mut output = Output {
        samples,
        patch_base,
    };
    if layout.groups() == 1 {
        single(&mut bits, layout, &mut output)?;
    } else {
        let ac = layout.lf_groups() + 2;
        if streams[1..ac].iter().any(|stream| !stream.is_empty()) {
            return Err(DecodeError::Unsupported);
        }
        multiple(&mut bits, &streams[ac..], layout, &mut output)?;
    }
    if let Some(mut rgb) = output.patch_base {
        for patch in patches {
            patch.apply(layout, references, &mut rgb);
        }
        for (dst, src) in output.samples.chunks_exact_mut(layout.channels).zip(rgb) {
            dst[..3].copy_from_slice(&src.map(|value| value.round().clamp(0.0, 255.0) as u8));
        }
    }
    Ok(())
}

fn single(bits: &mut Bits<'_>, layout: Layout, output: &mut Output<'_>) -> Result<()> {
    let global = global(bits, layout)?;
    let group = Region::at(layout, 0);
    let shapes = [PlaneShape::pixels(group.width, group.height); 4];
    let header = GroupHeader::read(bits, &shapes[..layout.channels], layout.xyb)?;
    let local = (!header.shared)
        .then(|| PlaneCoding::read(bits))
        .transpose()?;
    let coding = local
        .as_ref()
        .or(global.as_ref())
        .ok_or(DecodeError::Invalid)?;
    let plan = match header.transform {
        Transform::Squeeze(axes) => {
            return squeezed(
                *bits,
                layout,
                output,
                group,
                &coding.tree,
                &coding.coding,
                axes,
            );
        }
        Transform::Color(plan) => plan,
    };
    let mut planes = coding.decode_planes(bits, &plan.shapes, 0)?;
    bits.finish()?;
    plan.undo(&mut planes)?;
    group.write(&planes, layout, coding.tree.scaled, output)
}

fn multiple(
    bits: &mut Bits<'_>,
    sources: &[&[u8]],
    layout: Layout,
    output: &mut Output<'_>,
) -> Result<()> {
    if layout.xyb {
        return Err(DecodeError::Unsupported);
    }
    let global = global(bits, layout)?;
    let shapes = [PlaneShape::pixels(layout.width, layout.height); 4];
    let (plan, metadata, global_scaled) =
        read_global_color(bits, global.as_ref(), &shapes[..layout.channels])?;
    let channels = plan.shapes.len() - metadata.len();
    let first_stream = 3 * layout.lf_groups() + 18;
    for (index, &source) in sources.iter().enumerate() {
        let group = Region::at(layout, index);
        let mut bits = Bits::new(source);
        let shapes = [PlaneShape::pixels(group.width, group.height); 4];
        let header = GroupHeader::read(&mut bits, &shapes[..channels], false)?;
        let local_plan = header.transform.color()?;
        let local = (!header.shared)
            .then(|| PlaneCoding::read(&mut bits))
            .transpose()?;
        let coding = local
            .as_ref()
            .or(global.as_ref())
            .ok_or(DecodeError::Invalid)?;
        let mut planes =
            coding.decode_planes(&mut bits, &local_plan.shapes, first_stream + index)?;
        bits.finish()?;
        local_plan.undo(&mut planes)?;
        if !metadata.is_empty() {
            planes.splice(0..0, metadata.iter().cloned());
        }
        plan.undo(&mut planes)?;
        group.write(&planes, layout, global_scaled || coding.tree.scaled, output)?;
    }
    Ok(())
}

fn squeezed(
    bits: Bits<'_>,
    layout: Layout,
    output: &mut Output<'_>,
    group: Region,
    tree: &Tree,
    coding: &Coding,
    axes: Vec<Axis>,
) -> Result<()> {
    if tree.references_planes || coding.has_copy() {
        return Err(DecodeError::Unsupported);
    }
    let full = Shape {
        width: group.width,
        height: group.height,
    };
    let mut base = full;
    let mut stages = Vec::with_capacity(axes.len());
    for axis in axes {
        if axis.inner(base) < 2 {
            return Err(DecodeError::Invalid);
        }
        let (reduced, detail) = axis.split(base);
        stages.push((axis, base, detail));
        base = reduced;
    }
    let mut symbols = Symbols::new(
        bits,
        coding,
        full.width,
        full.width * full.height * layout.channels,
    )?;
    let mut planes = Vec::with_capacity(layout.channels);
    for channel in 0..3 {
        planes.push(read_plane(
            &mut symbols,
            tree,
            base.width,
            base.height,
            channel,
            0,
            &[],
        )?);
    }
    let mut channel = 3;
    for (axis, full, detail) in stages.into_iter().rev() {
        for plane in &mut planes {
            let values = read_plane(
                &mut symbols,
                tree,
                detail.width,
                detail.height,
                channel,
                0,
                &[],
            )?;
            *plane = axis
                .combine(full, plane, |at, _| i32::from(values[at]))
                .ok_or(DecodeError::Invalid)?;
            channel += 1;
        }
    }
    if layout.channels == 4 {
        planes.push(read_plane(
            &mut symbols,
            tree,
            full.width,
            full.height,
            channel,
            0,
            &[],
        )?);
    }
    symbols.finish()?;
    if !layout.xyb {
        color::undo_rct(&mut planes[..3], 6)?;
    }
    group.write(&planes, layout, tree.scaled, output)
}

struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Region {
    fn at(layout: Layout, index: usize) -> Self {
        let across = layout.width.div_ceil(layout.group_side);
        let x = (index % across) * layout.group_side;
        let y = (index / across) * layout.group_side;
        Self {
            x,
            y,
            width: layout.group_side.min(layout.width - x),
            height: layout.group_side.min(layout.height - y),
        }
    }

    fn write(
        self,
        planes: &[Vec<i16>],
        layout: Layout,
        scaled: bool,
        output: &mut Output<'_>,
    ) -> Result<()> {
        for y in 0..self.height {
            let start = (self.y + y) * layout.width + self.x;
            let mut patch_row = output
                .patch_base
                .as_mut()
                .map(|base| &mut base[start..][..self.width]);
            let row =
                &mut output.samples[start * layout.channels..][..self.width * layout.channels];
            for (x, pixel) in row.chunks_exact_mut(layout.channels).enumerate() {
                let at = y * self.width + x;
                let [a, b, c] = [planes[0][at], planes[1][at], planes[2][at]];
                if let Some(base) = patch_row.as_deref_mut() {
                    base[x] = [a, b, c].map(f32::from);
                } else {
                    let rgb = if layout.xyb {
                        xyb::render(a, b, c)
                    } else if scaled {
                        [a, b, c].map(|value| value.clamp(0, 255) as u8)
                    } else {
                        [byte(a)?, byte(b)?, byte(c)?]
                    };
                    pixel[..3].copy_from_slice(&rgb);
                }
                if layout.channels == 4 {
                    pixel[3] = byte(planes[3][at])?;
                }
            }
        }
        Ok(())
    }
}

fn byte(value: i16) -> Result<u8> {
    u8::try_from(value).map_err(|_| DecodeError::Invalid)
}

fn read_plane(
    symbols: &mut Symbols<'_, '_>,
    tree: &Tree,
    width: usize,
    height: usize,
    channel: usize,
    stream: usize,
    previous: &[&[i16]],
) -> Result<Vec<i16>> {
    let mut values = Vec::<i16>::new();
    values
        .try_reserve_exact(width * height)
        .map_err(|_| DecodeError::Allocation)?;
    let mut weighted = tree.weighted.then(|| weighted::Predictor::new(width));
    for y in 0..height {
        let row = y * width;
        let mut left = if y > 0 { values[row - width] } else { 0 };
        let mut left_left = left;
        let mut diagonal = left;
        let mut previous_gradient = 0;
        for x in 0..width {
            let at = row + x;
            let west_west = if x > 1 { left_left } else { left };
            let top = if y == 0 { left } else { values[at - width] };
            let top_right = if y > 0 && x + 1 < width {
                values[at - width + 1]
            } else {
                top
            };
            let far_right = if y > 0 && x + 2 < width {
                values[at - width + 2]
            } else {
                top_right
            };
            let top_top = if y > 1 { values[at - 2 * width] } else { top };
            let estimate = weighted
                .as_ref()
                .map(|wp| wp.estimate(x, left, top, top_right));
            let gradient = left + top - diagonal;
            let (predictor, context, multiplier, offset) = tree.context(|property| {
                let value = match property {
                    0 => channel as i32,
                    1 => stream as i32,
                    2 => y as i32,
                    3 => x as i32,
                    4 => i32::from(top).abs(),
                    5 => i32::from(left).abs(),
                    6 => i32::from(top),
                    7 => i32::from(left),
                    8 => i32::from(left - previous_gradient),
                    9 => i32::from(gradient),
                    10 => i32::from(left - diagonal),
                    11 => i32::from(diagonal - top),
                    12 => i32::from(top - top_right),
                    13 => i32::from(top - top_top),
                    14 => i32::from(left - west_west),
                    15 => i32::from(estimate.as_ref().map_or(0, |estimate| estimate.context)),
                    16..=31 => {
                        let property = usize::from(property) - 16;
                        previous.iter().rev().nth(property / 4).map_or(0, |plane| {
                            let value = if property % 4 < 2 {
                                plane[at]
                            } else {
                                reference(plane, at, x, y, width)
                            };
                            let value = i32::from(value);
                            if property % 2 == 0 {
                                value.abs()
                            } else {
                                value
                            }
                        })
                    }
                    _ => return Err(DecodeError::Unsupported),
                };
                Ok(value)
            })?;
            let prediction = match predictor {
                0 => 0,
                1 => i32::from(left),
                2 => i32::from(top),
                3 => (i32::from(left) + i32::from(top)) / 2,
                4 => i32::from(if top.abs_diff(diagonal) < left.abs_diff(diagonal) {
                    left
                } else {
                    top
                }),
                5 => i32::from(gradient.clamp(left.min(top), left.max(top))),
                6 => i32::from(estimate.as_ref().ok_or(DecodeError::Invalid)?.sample()),
                7 => i32::from(top_right),
                8 => i32::from(diagonal),
                9 => i32::from(west_west),
                10 => (i32::from(left) + i32::from(diagonal)) / 2,
                11 => (i32::from(diagonal) + i32::from(top)) / 2,
                12 => (i32::from(top) + i32::from(top_right)) / 2,
                13 => {
                    (6 * i32::from(top) - 2 * i32::from(top_top)
                        + 7 * i32::from(left)
                        + i32::from(west_west)
                        + i32::from(far_right)
                        + 3 * i32::from(top_right)
                        + 8)
                        / 16
                }
                _ => return Err(DecodeError::Unsupported),
            };
            let value = entropy::signed(symbols.next(context)?)
                .checked_mul(multiplier)
                .and_then(|residual| prediction.checked_add(residual))
                .and_then(|value| value.checked_add(offset))
                .ok_or(DecodeError::Invalid)?;
            if !(-2048..=2048).contains(&value) {
                return Err(DecodeError::Invalid);
            }
            let value = value as i16;
            if let (Some(weighted), Some(estimate)) = (&mut weighted, estimate) {
                weighted.update(x, value, &estimate);
            }
            values.push(value);
            previous_gradient = gradient;
            left_left = left;
            left = value;
            diagonal = if y == 0 { left } else { top };
        }
        if let Some(weighted) = &mut weighted {
            weighted.end_row();
        }
    }
    Ok(values)
}

fn reference(plane: &[i16], at: usize, x: usize, y: usize, width: usize) -> i16 {
    let left = if x != 0 { plane[at - 1] } else { 0 };
    let top = if y != 0 { plane[at - width] } else { left };
    let diagonal = if x != 0 && y != 0 {
        plane[at - width - 1]
    } else {
        0
    };
    if y == 0 {
        plane[at] - left
    } else {
        plane[at] - (left + top - diagonal).clamp(left.min(top), left.max(top))
    }
}
