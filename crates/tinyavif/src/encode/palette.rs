//! Color tables and index maps for the AV1 intra palette modes.

use super::range::{RangeReader, RangeWriter};

const MAX_COLORS: usize = 8;
const MAX_BLOCK_SIDE: usize = 64;
const COLOR_CONTEXT: [usize; 9] = [0, 0, 0, 0, 0, 4, 3, 2, 1];

#[derive(Clone, Copy)]
pub(super) struct Palette<const C: usize> {
    colors: [[u8; C]; MAX_COLORS],
    size: u8,
}

impl<const C: usize> Palette<C> {
    /// Return the exact palette for the block when its values fit.
    pub(super) fn collect(
        width: usize,
        height: usize,
        pixel: impl Fn(usize, usize) -> [u8; C],
    ) -> Option<Self> {
        debug_assert!(C == 1 || C == 2);
        let mut colors = [[0; C]; MAX_COLORS];
        let mut size = 0;
        for row in 0..height {
            for col in 0..width {
                let color = pixel(col, row);
                if colors[..size].contains(&color) {
                    continue;
                }
                if size == MAX_COLORS {
                    return None;
                }
                colors[size] = color;
                size += 1;
            }
        }
        if size == 0 {
            return None;
        }
        if size == 1 {
            // The syntax requires two entries even when the map uses only one.
            colors[1] = colors[0];
            colors[1][0] = colors[1][0].wrapping_add(1);
            size = 2;
        }
        colors[..size].sort_unstable();
        Some(Self {
            colors,
            size: size as u8,
        })
    }

    pub(super) fn size(self) -> usize {
        self.size as usize
    }

    fn colors(&self) -> &[[u8; C]] {
        &self.colors[..self.size()]
    }

    fn write_colors(&self, writer: &mut RangeWriter, above: Option<&Self>, left: Option<&Self>) {
        let mut cache = [0; MAX_COLORS * 2];
        let cache = Self::cached_values(above, left, &mut cache);

        let mut used = 0u16;
        let all = (1u16 << self.size()) - 1;
        let mut previous = None;
        for &first in cache.iter() {
            if previous == Some(first) {
                continue;
            }
            previous = Some(first);
            let entry = self.colors().iter().position(|color| color[0] == first);
            writer.bit(entry.is_some());
            if let Some(index) = entry {
                // The cache selects U values, so a repeated U with another V
                // still needs an explicit U entry after the cache selectors.
                used |= 1 << index;
                if used == all {
                    break;
                }
            }
        }

        let mut explicit = [0u8; MAX_COLORS];
        let mut count = 0;
        for (index, color) in self.colors().iter().enumerate() {
            if used & (1 << index) == 0 {
                explicit[count] = color[0];
                count += 1;
            }
        }
        if let Some((&first, rest)) = explicit[..count].split_first() {
            writer.literal(u32::from(first), 8);
            if !rest.is_empty() {
                // Y deltas are positive. U deltas may be zero for two U,V
                // pairs with the same U component.
                let min_delta = u16::from(C == 1);
                let max_code = explicit[..count]
                    .windows(2)
                    .map(|pair| u16::from(pair[1]) - u16::from(pair[0]) - min_delta)
                    .max()
                    .unwrap_or_default();
                let mut bits = bit_width(max_code).max(5);
                writer.literal((bits - 5) as u32, 2);

                let mut previous = u16::from(first);
                let mut range = 256 - previous - min_delta;
                for &value in rest {
                    let value = u16::from(value);
                    let delta = value - previous;
                    writer.literal(u32::from(delta - min_delta), bits);
                    range -= delta;
                    bits = bits.min(bit_width(range.saturating_sub(1)));
                    previous = value;
                }
            }
        }

        if C == 2 {
            // Transmit V values in palette order with the literal syntax.
            writer.bit(false);
            for color in self.colors() {
                writer.literal(u32::from(color[1]), 8);
            }
        }
    }

    fn cached_values<'a>(
        above: Option<&Self>,
        left: Option<&Self>,
        cache: &'a mut [u8; MAX_COLORS * 2],
    ) -> &'a [u8] {
        let mut count = 0;
        for neighbor in above.into_iter().chain(left) {
            for color in neighbor.colors() {
                cache[count] = color[0];
                count += 1;
            }
        }
        let values = &mut cache[..count];
        values.sort_unstable();
        values
    }

    fn read_colors(
        reader: &mut RangeReader<'_>,
        size: usize,
        above: Option<&Self>,
        left: Option<&Self>,
    ) -> Option<Self> {
        let mut cache = [0; MAX_COLORS * 2];
        let cache = Self::cached_values(above, left, &mut cache);
        let mut values = [0; MAX_COLORS];
        let mut count = 0;
        let mut previous = None;
        for &value in cache {
            if previous == Some(value) {
                continue;
            }
            previous = Some(value);
            if reader.bit() {
                values[count] = value;
                count += 1;
                if count == size {
                    break;
                }
            }
        }

        if count < size {
            let mut value = reader.literal(8) as u16;
            values[count] = value as u8;
            count += 1;
            if count < size {
                let mut bits = 5 + reader.literal(2) as usize;
                let min_delta = u16::from(C == 1);
                let mut range = 256 - value - min_delta;
                for entry in &mut values[count..size] {
                    let delta = reader.literal(bits) as u16 + min_delta;
                    value += delta;
                    *entry = u8::try_from(value).ok()?;
                    range = range.checked_sub(delta)?;
                    bits = bits.min(bit_width(range.saturating_sub(1)));
                }
            }
        }
        values[..size].sort_unstable();

        let mut colors = [[0; C]; MAX_COLORS];
        if C == 2 && reader.bit() {
            return None; // The supported chroma palette uses literal V values.
        }
        for i in 0..size {
            colors[i][0] = values[i];
            if C == 2 {
                colors[i][1] = reader.literal(8) as u8;
            }
        }
        colors[..size]
            .windows(2)
            .all(|pair| pair[0] < pair[1])
            .then_some(Self {
                colors,
                size: size as u8,
            })
    }

    fn write_map(
        &self,
        writer: &mut RangeWriter,
        cdf: &mut [[u16; 9]; 5],
        width: usize,
        height: usize,
        pixel: impl Fn(usize, usize) -> [u8; C],
    ) {
        // A palette map covers the visible mode-info grid. AV1 rounds the
        // dimension of that grid to multiples of eight samples.
        let cols = width.div_ceil(8) * 8;
        let rows = height.div_ceil(8) * 8;
        let mut indices = [0u8; MAX_BLOCK_SIDE * MAX_BLOCK_SIDE];

        for row in 0..rows {
            for col in 0..cols {
                let color = pixel(col.min(width - 1), row.min(height - 1));
                indices[row * cols + col] =
                    self.colors()
                        .binary_search(&color)
                        .expect("pixel belongs to the block palette") as u8;
            }
        }

        let size = self.size();
        writer.uniform(size, usize::from(indices[0]));

        for diagonal in 1..rows + cols - 1 {
            let first = diagonal.saturating_sub(rows - 1);
            let last = diagonal.min(cols - 1);
            for col in (first..=last).rev() {
                let row = diagonal - col;
                let index = row * cols + col;
                let scores = map_scores(&indices, col, row, cols);
                let (context, symbol) = index_context(&scores[..size], usize::from(indices[index]));
                writer.symbol(symbol, &mut cdf[context][..=size]);
            }
        }
    }

    fn read_map(
        &self,
        reader: &mut RangeReader<'_>,
        cdf: &mut [[u16; 9]; 5],
        width: usize,
        height: usize,
        mut output: impl FnMut(usize, usize, [u8; C]),
    ) {
        let cols = width.div_ceil(8) * 8;
        let rows = height.div_ceil(8) * 8;
        let mut indices = [0u8; MAX_BLOCK_SIDE * MAX_BLOCK_SIDE];
        let size = self.size();
        indices[0] = reader.uniform(size) as u8;
        output(0, 0, self.colors[usize::from(indices[0])]);
        for diagonal in 1..rows + cols - 1 {
            let first = diagonal.saturating_sub(rows - 1);
            let last = diagonal.min(cols - 1);
            for col in (first..=last).rev() {
                let row = diagonal - col;
                let scores = map_scores(&indices, col, row, cols);
                let (context, _) = index_context(&scores[..size], 0);
                let rank = reader.symbol(&mut cdf[context][..=size]);
                let index = (0..size)
                    .find(|&i| index_context(&scores[..size], i).1 == rank)
                    .expect("each palette entry has a distinct rank");
                indices[row * cols + col] = index as u8;
                output(col, row, self.colors[index]);
            }
        }
    }
}

fn map_scores(indices: &[u8], col: usize, row: usize, cols: usize) -> [u8; MAX_COLORS] {
    let index = row * cols + col;
    let mut scores = [0; MAX_COLORS];
    if col != 0 {
        scores[usize::from(indices[index - 1])] += 2;
    }
    if row != 0 {
        scores[usize::from(indices[index - cols])] += 2;
        if col != 0 {
            scores[usize::from(indices[index - cols - 1])] += 1;
        }
    }
    scores
}

fn bit_width(value: u16) -> usize {
    (u16::BITS - value.leading_zeros()) as usize
}

fn index_context(scores: &[u8], index: usize) -> (usize, usize) {
    // The spec's stable ranking puts higher weights first and retains
    // palette order for equal weights. Only the top three weights and the
    // rank of the selected value are needed for the token.
    let mut best = [0; 3];
    let mut rank = 0;
    let selected = scores[index];
    for (entry, &weight) in scores.iter().enumerate() {
        rank += usize::from(weight > selected || (weight == selected && entry < index));
        if weight > best[0] {
            best = [weight, best[0], best[1]];
        } else if weight > best[1] {
            best[2] = best[1];
            best[1] = weight;
        } else if weight > best[2] {
            best[2] = weight;
        }
    }
    let hash = usize::from(best[0] + 2 * best[1] + 2 * best[2]);
    (COLOR_CONTEXT[hash], rank)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Palettes {
    pub(super) y: Option<Palette<1>>,
    pub(super) uv: Option<Palette<2>>,
}

type IndexCdfs = [[[u16; 9]; 5]; 7];

pub(super) struct PaletteCoder {
    select_y: [[[u16; 3]; 3]; 7],
    select_uv: [[u16; 3]; 2],
    size_y: [[u16; 8]; 7],
    size_uv: [[u16; 8]; 7],
    index_y: IndexCdfs,
    index_uv: IndexCdfs,
}

impl PaletteCoder {
    pub(super) fn new() -> Self {
        Self {
            select_y: SELECT_Y,
            select_uv: SELECT_UV,
            size_y: SIZE_Y,
            size_uv: SIZE_UV,
            index_y: INDEX_Y,
            index_uv: INDEX_UV,
        }
    }

    pub(super) fn write_modes(
        &mut self,
        writer: &mut RangeWriter,
        shape: [usize; 2],
        dc: [bool; 2],
        palettes: Palettes,
        above: Palettes,
        left: Palettes,
        reuse_above: bool,
    ) {
        debug_assert!(shape.iter().all(|&side| matches!(side, 8 | 16 | 32 | 64)));
        debug_assert!(dc[0] || palettes.y.is_none());
        debug_assert!(dc[1] || palettes.uv.is_none());
        let block = (shape[0].ilog2() + shape[1].ilog2() - 6) as usize;
        if dc[0] {
            let neighbors = usize::from(above.y.is_some()) + usize::from(left.y.is_some());
            writer.symbol(
                usize::from(palettes.y.is_some()),
                &mut self.select_y[block][neighbors],
            );
            if let Some(y) = palettes.y {
                writer.symbol(y.size() - 2, &mut self.size_y[block]);
                let above = if reuse_above { above.y.as_ref() } else { None };
                y.write_colors(writer, above, left.y.as_ref());
            }
        }

        if dc[1] {
            writer.symbol(
                usize::from(palettes.uv.is_some()),
                &mut self.select_uv[usize::from(palettes.y.is_some())],
            );
            if let Some(uv) = palettes.uv {
                writer.symbol(uv.size() - 2, &mut self.size_uv[block]);
                let above = if reuse_above { above.uv.as_ref() } else { None };
                uv.write_colors(writer, above, left.uv.as_ref());
            }
        }
    }

    pub(super) fn write_maps(
        &mut self,
        writer: &mut RangeWriter,
        width: usize,
        height: usize,
        palettes: Palettes,
        pixel: impl Fn(usize, usize) -> [u8; 3],
    ) {
        debug_assert!((1..=MAX_BLOCK_SIDE).contains(&width));
        debug_assert!((1..=MAX_BLOCK_SIDE).contains(&height));
        if let Some(y) = palettes.y {
            y.write_map(
                writer,
                &mut self.index_y[y.size() - 2],
                width,
                height,
                |col, row| [pixel(col, row)[0]],
            );
        }
        if let Some(uv) = palettes.uv {
            uv.write_map(
                writer,
                &mut self.index_uv[uv.size() - 2],
                width,
                height,
                |col, row| {
                    let [_, u, v] = pixel(col, row);
                    [u, v]
                },
            );
        }
    }

    pub(super) fn read_modes(
        &mut self,
        reader: &mut RangeReader<'_>,
        shape: [usize; 2],
        dc: [bool; 2],
        above: Palettes,
        left: Palettes,
        reuse_above: bool,
    ) -> Option<Palettes> {
        let block = (shape[0].ilog2() + shape[1].ilog2() - 6) as usize;
        let neighbors = usize::from(above.y.is_some()) + usize::from(left.y.is_some());
        let mut palettes = Palettes::default();
        if dc[0] && reader.symbol(&mut self.select_y[block][neighbors]) != 0 {
            let size = 2 + reader.symbol(&mut self.size_y[block]);
            let top = above.y.as_ref().filter(|_| reuse_above);
            palettes.y = Some(Palette::read_colors(reader, size, top, left.y.as_ref())?);
        }
        if dc[1] && reader.symbol(&mut self.select_uv[usize::from(palettes.y.is_some())]) != 0 {
            let size = 2 + reader.symbol(&mut self.size_uv[block]);
            let top = above.uv.as_ref().filter(|_| reuse_above);
            palettes.uv = Some(Palette::read_colors(reader, size, top, left.uv.as_ref())?);
        }
        Some(palettes)
    }

    pub(super) fn read_maps(
        &mut self,
        reader: &mut RangeReader<'_>,
        width: usize,
        height: usize,
        palettes: Palettes,
        mut output: impl FnMut(usize, usize, usize, u8),
    ) {
        if let Some(y) = palettes.y {
            y.read_map(
                reader,
                &mut self.index_y[y.size() - 2],
                width,
                height,
                |col, row, [value]| output(col, row, 0, value),
            );
        }
        if let Some(uv) = palettes.uv {
            uv.read_map(
                reader,
                &mut self.index_uv[uv.size() - 2],
                width,
                height,
                |col, row, [u, v]| {
                    output(col, row, 1, u);
                    output(col, row, 2, v);
                },
            );
        }
    }
}

// Normative initial CDFs from the AOMedia AV1 Bitstream and Decoding Process
// Specification, section 9.4. Each color-index row uses its first N+1 entries
// for an N-color palette, with the last entry holding the adaptation count.
const SELECT_Y: [[[u16; 3]; 3]; 7] = [
    [[31676, 32768, 0], [3419, 32768, 0], [1261, 32768, 0]],
    [[31912, 32768, 0], [2859, 32768, 0], [980, 32768, 0]],
    [[31823, 32768, 0], [3400, 32768, 0], [781, 32768, 0]],
    [[32030, 32768, 0], [3561, 32768, 0], [904, 32768, 0]],
    [[32309, 32768, 0], [7337, 32768, 0], [1462, 32768, 0]],
    [[32265, 32768, 0], [4015, 32768, 0], [1521, 32768, 0]],
    [[32450, 32768, 0], [7946, 32768, 0], [129, 32768, 0]],
];

const SELECT_UV: [[u16; 3]; 2] = [[32461, 32768, 0], [21488, 32768, 0]];

const SIZE_Y: [[u16; 8]; 7] = [
    [7952, 13000, 18149, 21478, 25527, 29241, 32768, 0],
    [7139, 11421, 16195, 19544, 23666, 28073, 32768, 0],
    [7788, 12741, 17325, 20500, 24315, 28530, 32768, 0],
    [8271, 14064, 18246, 21564, 25071, 28533, 32768, 0],
    [12725, 19180, 21863, 24839, 27535, 30120, 32768, 0],
    [9711, 14888, 16923, 21052, 25661, 27875, 32768, 0],
    [14940, 20797, 21678, 24186, 27033, 28999, 32768, 0],
];

const SIZE_UV: [[u16; 8]; 7] = [
    [8713, 19979, 27128, 29609, 31331, 32272, 32768, 0],
    [5839, 15573, 23581, 26947, 29848, 31700, 32768, 0],
    [4426, 11260, 17999, 21483, 25863, 29430, 32768, 0],
    [3228, 9464, 14993, 18089, 22523, 27420, 32768, 0],
    [3768, 8886, 13091, 17852, 22495, 27207, 32768, 0],
    [2464, 8451, 12861, 21632, 25525, 28555, 32768, 0],
    [1269, 5435, 10433, 18963, 21700, 25865, 32768, 0],
];

const INDEX_Y: IndexCdfs = [
    [
        [28710, 32768, 0, 0, 0, 0, 0, 0, 0],
        [16384, 32768, 0, 0, 0, 0, 0, 0, 0],
        [10553, 32768, 0, 0, 0, 0, 0, 0, 0],
        [27036, 32768, 0, 0, 0, 0, 0, 0, 0],
        [31603, 32768, 0, 0, 0, 0, 0, 0, 0],
    ],
    [
        [27877, 30490, 32768, 0, 0, 0, 0, 0, 0],
        [11532, 25697, 32768, 0, 0, 0, 0, 0, 0],
        [6544, 30234, 32768, 0, 0, 0, 0, 0, 0],
        [23018, 28072, 32768, 0, 0, 0, 0, 0, 0],
        [31915, 32385, 32768, 0, 0, 0, 0, 0, 0],
    ],
    [
        [25572, 28046, 30045, 32768, 0, 0, 0, 0, 0],
        [9478, 21590, 27256, 32768, 0, 0, 0, 0, 0],
        [7248, 26837, 29824, 32768, 0, 0, 0, 0, 0],
        [19167, 24486, 28349, 32768, 0, 0, 0, 0, 0],
        [31400, 31825, 32250, 32768, 0, 0, 0, 0, 0],
    ],
    [
        [24779, 26955, 28576, 30282, 32768, 0, 0, 0, 0],
        [8669, 20364, 24073, 28093, 32768, 0, 0, 0, 0],
        [4255, 27565, 29377, 31067, 32768, 0, 0, 0, 0],
        [19864, 23674, 26716, 29530, 32768, 0, 0, 0, 0],
        [31646, 31893, 32147, 32426, 32768, 0, 0, 0, 0],
    ],
    [
        [23132, 25407, 26970, 28435, 30073, 32768, 0, 0, 0],
        [7443, 17242, 20717, 24762, 27982, 32768, 0, 0, 0],
        [6300, 24862, 26944, 28784, 30671, 32768, 0, 0, 0],
        [18916, 22895, 25267, 27435, 29652, 32768, 0, 0, 0],
        [31270, 31550, 31808, 32059, 32353, 32768, 0, 0, 0],
    ],
    [
        [23105, 25199, 26464, 27684, 28931, 30318, 32768, 0, 0],
        [6950, 15447, 18952, 22681, 25567, 28563, 32768, 0, 0],
        [7560, 23474, 25490, 27203, 28921, 30708, 32768, 0, 0],
        [18544, 22373, 24457, 26195, 28119, 30045, 32768, 0, 0],
        [31198, 31451, 31670, 31882, 32123, 32391, 32768, 0, 0],
    ],
    [
        [21689, 23883, 25163, 26352, 27506, 28827, 30195, 32768, 0],
        [6892, 15385, 17840, 21606, 24287, 26753, 29204, 32768, 0],
        [5651, 23182, 25042, 26518, 27982, 29392, 30900, 32768, 0],
        [19349, 22578, 24418, 25994, 27524, 29031, 30448, 32768, 0],
        [31028, 31270, 31504, 31705, 31927, 32153, 32392, 32768, 0],
    ],
];

const INDEX_UV: IndexCdfs = [
    [
        [29089, 32768, 0, 0, 0, 0, 0, 0, 0],
        [16384, 32768, 0, 0, 0, 0, 0, 0, 0],
        [8713, 32768, 0, 0, 0, 0, 0, 0, 0],
        [29257, 32768, 0, 0, 0, 0, 0, 0, 0],
        [31610, 32768, 0, 0, 0, 0, 0, 0, 0],
    ],
    [
        [25257, 29145, 32768, 0, 0, 0, 0, 0, 0],
        [12287, 27293, 32768, 0, 0, 0, 0, 0, 0],
        [7033, 27960, 32768, 0, 0, 0, 0, 0, 0],
        [20145, 25405, 32768, 0, 0, 0, 0, 0, 0],
        [30608, 31639, 32768, 0, 0, 0, 0, 0, 0],
    ],
    [
        [24210, 27175, 29903, 32768, 0, 0, 0, 0, 0],
        [9888, 22386, 27214, 32768, 0, 0, 0, 0, 0],
        [5901, 26053, 29293, 32768, 0, 0, 0, 0, 0],
        [18318, 22152, 28333, 32768, 0, 0, 0, 0, 0],
        [30459, 31136, 31926, 32768, 0, 0, 0, 0, 0],
    ],
    [
        [22980, 25479, 27781, 29986, 32768, 0, 0, 0, 0],
        [8413, 21408, 24859, 28874, 32768, 0, 0, 0, 0],
        [2257, 29449, 30594, 31598, 32768, 0, 0, 0, 0],
        [19189, 21202, 25915, 28620, 32768, 0, 0, 0, 0],
        [31844, 32044, 32281, 32518, 32768, 0, 0, 0, 0],
    ],
    [
        [22217, 24567, 26637, 28683, 30548, 32768, 0, 0, 0],
        [7307, 16406, 19636, 24632, 28424, 32768, 0, 0, 0],
        [4441, 25064, 26879, 28942, 30919, 32768, 0, 0, 0],
        [17210, 20528, 23319, 26750, 29582, 32768, 0, 0, 0],
        [30674, 30953, 31396, 31735, 32207, 32768, 0, 0, 0],
    ],
    [
        [21239, 23168, 25044, 26962, 28705, 30506, 32768, 0, 0],
        [6545, 15012, 18004, 21817, 25503, 28701, 32768, 0, 0],
        [3448, 26295, 27437, 28704, 30126, 31442, 32768, 0, 0],
        [15889, 18323, 21704, 24698, 26976, 29690, 32768, 0, 0],
        [30988, 31204, 31479, 31734, 31983, 32325, 32768, 0, 0],
    ],
    [
        [21442, 23288, 24758, 26246, 27649, 28980, 30563, 32768, 0],
        [5863, 14933, 17552, 20668, 23683, 26411, 29273, 32768, 0],
        [3415, 25810, 26877, 27990, 29223, 30394, 31618, 32768, 0],
        [17965, 20084, 22232, 23974, 26274, 28402, 30390, 32768, 0],
        [31190, 31329, 31516, 31679, 31825, 32026, 32322, 32768, 0],
    ],
];
