use super::*;

#[derive(Clone, Copy)]
pub(super) struct FullSaoPolicy {
    pub(super) roles: u8,
    pub(super) scoped: bool,
    pub(super) rates: [i64; 3],
    pub(super) modes: [u8; 2],
    pub(super) trace: bool,
    pub(super) fast_kernel: bool,
    pub(super) luma_reference: Option<([i64; 3], [u8; 2])>,
}

pub(super) type PictureSaoSettings = [Option<([i64; 3], [u8; 2])>; 256];

pub(super) fn sao_modes(value: &str) -> Option<[u8; 2]> {
    let mode = |name| match name { "band" => Some(1), "edge" => Some(2), "both" => Some(3), _ => None };
    let (luma, chroma) = value.split_once(':').unwrap_or((value, value));
    Some([mode(luma)?, mode(chroma)?])
}

pub(super) fn read_sao_picture_settings(name: &str) -> Option<PictureSaoSettings> {
    let raw = crate::preset::tuning_var(name).ok()?;
    let mut pictures = [None; 256];
    for entry in raw.split(';') {
        let mut fields = entry.split(',');
        let y = fields.next()?.parse::<i64>().ok()?.clamp(1, 3200);
        let uv = fields.next()?;
        let (cb, cr) = uv.split_once(':').unwrap_or((uv, uv));
        let cb = cb.parse::<i64>().ok()?.clamp(1, 3200);
        let cr = cr.parse::<i64>().ok()?.clamp(1, 3200);
        let modes = sao_modes(fields.next()?)?;
        for field in fields {
            let index = usize::from(field.parse::<u8>().ok()?);
            if pictures[index].replace(([y, cb, cr], modes)).is_some() { return None; }
        }
    }
    Some(pictures)
}

pub(super) fn full_sao_kernel() -> u8 {
    crate::scoped_once!(u8, || match crate::preset::tuning_var("R281_SAO_KERNEL").as_deref() {
        Ok("rows") => 1,
        Ok("rates") => 2,
        Ok("both") => 3,
        _ => 0,
    })
}

pub(super) fn factored_sao_search() -> bool {
    cfg!(r290_sao_search) && crate::scoped_once!(bool, || {
        crate::preset::tuning_var("R290_SAO_SEARCH").as_deref() == Ok("1")
    })
}

#[cfg(r324_sao_detail)]
pub(super) fn sao_detail_weight(poc: u8, modes: u8) -> i64 {
    if modes & 2 == 0 {
        return 0;
    }
    (&crate::scoped_once!(Option<(i64, [bool; 256])>, || {
        let raw = crate::preset::tuning_var("R324_SAO_DETAIL").ok()?;
        let mut fields = raw.split(',');
        let weight = fields.next()?.parse::<i64>().ok()?.clamp(0, 800);
        let mut allowed = [false; 256];
        for field in fields {
            allowed[usize::from(field.parse::<u8>().ok()?)] = true;
        }
        Some((weight, allowed))
    })).as_ref().map_or(0, |(weight, allowed)| {
        if allowed[usize::from(poc)] { *weight } else { 0 }
    })
}

#[cfg(target_arch = "aarch64")]
mod full_sao_neon;

pub(super) fn vector_sao_statistics() -> bool {
    cfg!(target_arch = "aarch64") && crate::scoped_once!(bool, || {
        crate::preset::tuning_var("R283_SAO_NEON").as_deref() == Ok("1")
    })
}

impl FullSaoPolicy {
    pub(super) fn configured() -> Option<Self> {
        if !cfg!(r148_record_bins) {
            return None;
        }
        crate::scoped_once!(Option<FullSaoPolicy>, || {
            let raw = crate::preset::tuning_var("R251_FULL_SAO").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 15;
            let luma_rate = fields.next()?.parse::<i64>().ok()?.clamp(1, 3200);
            let chroma_rate = fields.next()?.parse::<i64>().ok()?.clamp(0, 3200);
            let modes = sao_modes(fields.next()?)?;
            (roles != 0 && fields.next().is_none()).then_some(Self {
                roles,
                scoped: false,
                rates: [luma_rate, chroma_rate, chroma_rate],
                modes,
                trace: crate::preset::tuning_var_os("R251_SAO_TRACE").is_some(),
                fast_kernel: false,
                luma_reference: None,
            })
        })
    }

    pub(super) fn for_picture(role: u8, neutral_chroma: bool, poc: u8) -> Option<Self> {
        let configured = || Self::configured().filter(|policy| policy.roles & role != 0);
        #[cfg(r327_scoped_sao)]
        let mut policy = Self::scoped_anchor(role, poc).or_else(configured)?;
        #[cfg(not(r327_scoped_sao))]
        let mut policy = configured()?;
        if role == 8 {
            static LEAF: OnceLock<Option<PictureSaoSettings>> = OnceLock::new();
            let list = LEAF.get_or_init(|| read_sao_picture_settings("R281_LEAF_SAO"));
            if let Some((rates, modes)) = list.as_ref().and_then(|pictures| pictures[usize::from(poc)]) {
                policy.rates = rates;
                policy.modes = modes;
            }
        }
        let overrides = (&crate::scoped_once!(Option<(PictureSaoSettings, bool)>, || Some((read_sao_picture_settings("R282_SAO")?,
            crate::preset::tuning_var("R282_SAO_KEEP_LUMA").as_deref() == Ok("1")))));
        if let Some((rates, modes, keep_luma)) = overrides.as_ref().and_then(|(pictures, keep)| {
            pictures[usize::from(poc)].map(|(rates, modes)| (rates, modes, *keep))
        }) {
            if keep_luma && !neutral_chroma && policy.rates[1] != 0 {
                policy.luma_reference = Some((policy.rates, policy.modes));
            }
            if !keep_luma || !neutral_chroma && policy.rates[1] != 0 {
                policy.rates = rates;
                policy.modes = modes;
            }
        }
        if neutral_chroma {
            policy.rates[1..].fill(0);
        }
        Some(policy)
    }

    #[cfg(r327_scoped_sao)]
    pub(super) fn scoped_anchor(role: u8, poc: u8) -> Option<Self> {
        if role != 2 || !cfg!(r148_record_bins) {
            return None;
        }
        static ANCHORS: OnceLock<Option<PictureSaoSettings>> = OnceLock::new();
        let (rates, modes) = ANCHORS.get_or_init(|| read_sao_picture_settings("R327_ANCHOR_SAO"))
            .as_ref()?[usize::from(poc)]?;
        Some(Self { roles: role, scoped: true, rates, modes, trace: crate::preset::tuning_var_os("R251_SAO_TRACE").is_some(),
                    fast_kernel: false, luma_reference: None })
    }
}

#[cfg(test)]
mod full_sao_kernel_tests {
    use super::*;

    #[cfg(r290_sao_search)]
    #[test]
    fn full_sao_quadratic_preserves_offset_and_score() {
        for count in [0, 1, 2, 3, 5, 9, 16, 31, 63, 127, 511, 4096] {
            for delta in -64..=64 {
                for error in [delta, delta * count / 5, delta * count] {
                    let stats = OffsetStats { count, error };
                    for lambda in [0, 1, 2, 11, 29, 78, 361, 1023, 4800] {
                        for (lo, hi, sign) in [(-7, 7, true), (-7, 0, false), (0, 7, false)] {
                            assert_eq!(stats.optimize(lo, hi, 7, lambda, sign),
                                       stats.optimize_full_sao(lo, hi, lambda, sign));
                        }
                    }
                }
            }
        }
    }

    #[cfg(r290_sao_search)]
    #[test]
    fn factored_sao_search_preserves_choices_and_ties() {
        let mut seed = 0u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        for trial in 0..8192 {
            let stats = std::array::from_fn(|_| {
                let mut cell = || {
                    let count = i64::from((next() >> 20) & 1023);
                    let error = i64::from(((next() >> 25) as i32) - 63) * count / 12;
                    OffsetStats { count, error }
                };
                SaoStatistics { bands: std::array::from_fn(|_| cell()),
                    edges: std::array::from_fn(|_| std::array::from_fn(|_| cell())) }
            });
            let chroma = (trial & 1) != 0;
            let luma = match trial % 4 {
                0 => Some(SampleOffset::None),
                1 => Some(SampleOffset::Band(30, [-1, 2, 1, -3])),
                _ => None,
            };
            let neighbour = if chroma {
                [SampleOffset::Edge(0, [2, 0, -1, -3]), SampleOffset::Band(4, [2, -1, 3, 0]),
                 SampleOffset::Band(17, [0, 1, -7, 1])]
            } else {
                [SampleOffset::Edge(0, [2, 0, -1, -3]), SampleOffset::None, SampleOffset::None]
            };
            let xy = [if trial & 2 != 0 { 32 } else { 0 }, if trial & 4 != 0 { 32 } else { 0 }];
            let neighbours = [(xy[0] != 0).then_some(neighbour),
                              (xy[1] != 0).then_some([SampleOffset::None; 3])];
            let selection = FullSaoSelection { xy, range: 256 + (next() as u16 & 255),
                syntax: [Context::new(153, 23), Context::new(200, 27)],
                prices: [11, 1 + i64::from(next() & 127), 1 + i64::from(next() & 127)],
                chroma, modes: [1 + (trial % 3) as u8, 1 + ((trial / 3) % 3) as u8],
                fast_rate: true, factored: false, luma };
            assert!(selection.choose(&stats, neighbours, |_| 0) ==
                    FullSaoSelection { factored: true, ..selection }.choose(&stats, neighbours, |_| 0));
        }
    }

    #[test]
    fn every_sao_price_matches_the_counting_writer() {
        let luma = [SampleOffset::None, SampleOffset::Band(29, [0, -7, 4, -1]),
                    SampleOffset::Edge(2, [7, 0, -2, -6])];
        let chroma = [[SampleOffset::None; 2],
                      [SampleOffset::Band(8, [-1, 7, -7, 0]), SampleOffset::Band(3, [6, 0, 1, -6])],
                      [SampleOffset::Edge(3, [7, 2, 0, -7]), SampleOffset::Edge(3, [0, 1, -1, -2])]];
        for init in [32, 107, 153, 201] {
            let states = [Context::new(153, 23), Context::new(init, 27)];
            for range in 256..512 {
                for xy in [[0, 0], [16, 0], [0, 32], [32, 32]] {
                    for use_chroma in [false, true] {
                        let prefix = sao_prefix_rates(range, states, xy, use_chroma);
                        for y in luma {
                            for pair @ [cb, cr] in chroma.into_iter().take(if use_chroma { 3 } else { 1 }) {
                                let mut counter = Cabac::counter(range);
                                let mut contexts = states;
                                write_full_sao(&mut counter, &mut contexts, xy, [y, cb, cr], None, use_chroma);
                                let fast = prefix[usize::from(y != SampleOffset::None)][usize::from(cb != SampleOffset::None)]
                                    + sao_luma_payload(y) + sao_chroma_payload(pair);
                                assert_eq!(fast, counter.bits_q8(range));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sao_row_statistics_respect_visible_and_padded_edges() {
        for [width, height, stride, rows] in [[1, 1, 1, 1], [5, 3, 8, 8], [8, 8, 8, 8], [9, 11, 12, 12]] {
            let source: Vec<u8> = (0..width * height).map(|i| (133 * i + 3) as u8).collect();
            let reconstructed = (0..stride * rows).map(|i| (177 * i + 19) as u8 as i16).collect();
            let plane = Plane { source: &source, width, height, stride, rows, reconstructed: FrameBuf::from_vec(reconstructed) };
            for y in 0..=height {
                for x in 0..=width {
                    let region = SaoRegion { plane: &plane, xy: [x, y], side: 4 };
                    for modes in 1..=3 {
                        let expected = region.statistics(modes);
                        let unpack = |stats: SaoStatistics| {
                            stats.bands.into_iter().chain(stats.edges.into_iter().flatten())
                                .map(|value| (value.count, value.error)).collect::<Vec<_>>()
                        };
                        assert_eq!(unpack(expected), unpack(region.statistics_rows(modes, false)));
                    }
                }
            }
        }
    }

    #[test]
    fn flat_sao_preserves_band_error_and_neighbour_edges() {
        let source: Vec<u8> = (0..35*34).map(|i| (i * 13) as u8).collect();
        for level in [7, 8, 90, 247, 248] {
            let mut plane = Plane {
                source: &source, width: 35, height: 34, stride: 40, rows: 40,
                reconstructed: FrameBuf::from_vec(vec![level; 40*40]),
            };
            for changed in [None, Some(0), Some(33), Some(33*40+33), Some(20*40+10)] {
                plane.reconstructed.fill(level);
                if let Some(i) = changed { plane.reconstructed[i] += 1; }
                for xy in [[1,1], [0,0], [32,32]] {
                    let region = SaoRegion { plane: &plane, xy, side: 32 };
                    for modes in 1..=3 {
                        let unpack = |s: SaoStatistics| s.bands.into_iter().chain(s.edges.into_iter().flatten())
                            .map(|v| (v.count, v.error)).collect::<Vec<_>>();
                        assert_eq!(unpack(region.statistics(modes)), unpack(region.statistics_rows(modes, true)));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sao_vector_histograms_match_scalar_including_partial_blocks() {
        let [width, height, stride, rows] = [137, 99, 144, 104];
        let source: Vec<u8> = (0..width * height)
            .map(|i| (113 * (i / 3) + 7 * i / width + 17) as u8).collect();
        let reconstructed = (0..stride * rows)
            .map(|i| i16::from((71 * (i / 5) + 13 * i / stride + 9) as u8)).collect();
        let plane = Plane { source: &source, width, height, stride, rows, reconstructed: FrameBuf::from_vec(reconstructed) };
        for side in [4, 16, 32, 64] {
            for x in [0, 1, 7, 32, 120, 129, width] {
                for y in [0, 1, 11, 32, 96, height] {
                    for modes in 1..=3 {
                        let region = SaoRegion { plane: &plane, xy: [x, y], side };
                        let unpack = |stats: SaoStatistics| {
                            stats.bands.into_iter().chain(stats.edges.into_iter().flatten())
                                .map(|value| (value.count, value.error)).collect::<Vec<_>>()
                        };
                        assert_eq!(unpack(region.statistics(modes)), unpack(region.statistics_rows(modes, true)));
                    }
                }
            }
        }
    }

    #[test]
    fn sao_merge_prefix_rates_match_the_counting_writer() {
        for init in [32, 107, 153, 201] {
            let states = [Context::new(153, 23), Context::new(init, 27)];
            for range in 256..512 {
                for xy @ [x, y] in [[0, 0], [16, 0], [0, 32], [32, 32]] {
                    for use_chroma in [false, true] {
                        let (prefix, merge_rates) = sao_prefix_and_merge_rates(range, states, xy, use_chroma);
                        assert_eq!(prefix, sao_prefix_rates(range, states, xy, use_chroma));
                        for (index, source) in [SaoSource::Left, SaoSource::Above].into_iter().enumerate() {
                            if (index == 0 && x == 0) || (index == 1 && y == 0) {
                                continue;
                            }
                            let mut counter = Cabac::counter(range);
                            let mut contexts = states;
                            write_full_sao(
                                &mut counter,
                                &mut contexts,
                                xy,
                                [SampleOffset::None; 3],
                                Some(source),
                                use_chroma,
                            );
                            assert_eq!(merge_rates[index], counter.bits_q8(range));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sao_apply_matches_scalar_reference_across_boundaries_and_clamps() {
        let [width, height, stride, rows] = [137, 99, 144, 104];
        let source = vec![0u8; width * height];
        let reconstructed: Vec<i16> = (0..stride * rows)
            .map(|i| match i % 17 {
                0 => 0,
                1 => 1,
                2 => 254,
                3 => 255,
                _ => i16::from((71 * (i / 5) + 13 * i / stride + 9) as u8),
            })
            .collect();
        let base_u8: Vec<u8> = reconstructed.iter().map(|&v| v as u8).collect();
        let plane = Plane { source: &source, width, height, stride, rows, reconstructed: FrameBuf::from_vec(reconstructed) };
        let offsets = [
            SampleOffset::None,
            SampleOffset::Band(0, [0, 0, 0, 0]),
            SampleOffset::Band(0, [7, -7, 3, -4]),
            SampleOffset::Band(30, [-7, 7, -5, 6]),
            SampleOffset::Edge(0, [0, 0, 0, 0]),
            SampleOffset::Edge(0, [7, 2, -3, -7]),
            SampleOffset::Edge(1, [5, 0, -1, -6]),
            SampleOffset::Edge(2, [4, 7, -7, -2]),
            SampleOffset::Edge(3, [6, 1, -4, -7]),
        ];
        for side in [4, 16, 32, 64] {
            for x in [0, 1, 7, 32, 120, 129, stride] {
                for y in [0, 1, 11, 32, 96, rows] {
                    let region = SaoRegion { plane: &plane, xy: [x, y], side };
                    for offset in offsets {
                        let mut expected = base_u8.clone();
                        let bottom = (y + side).min(rows);
                        let right = (x + side).min(stride);
                        match offset {
                            SampleOffset::None => {}
                            SampleOffset::Band(start, vals) => {
                                ChromaSaoBand { start, offsets: vals }
                                    .apply_region(&mut expected, stride, rows, [x, y], side);
                            }
                            SampleOffset::Edge(dir, vals) => {
                                for row in y..bottom {
                                    for col in x..right {
                                        let at = row * stride + col;
                                        let before = plane.reconstructed[at];
                                        if let Some(class) = region.edge_class([col, row], dir, before) {
                                            expected[at] = (before as u8).saturating_add_signed(vals[class]);
                                        }
                                    }
                                }
                            }
                        }
                        let mut actual = base_u8.clone();
                        region.apply(&mut actual, offset);
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct SaoStatistics {
    pub(super) bands: [OffsetStats; 32],
    pub(super) edges: [[OffsetStats; 4]; 4],
}

impl SaoStatistics {
    pub(super) fn gain(&self, offset: SampleOffset) -> i64 {
        match offset {
            SampleOffset::None => 0,
            SampleOffset::Band(start, offsets) => offsets.into_iter().enumerate()
                .map(|(i, value)| self.bands[(start + i) & 31].gain(value)).sum(),
            SampleOffset::Edge(direction, offsets) => self.edges[direction].into_iter()
                .zip(offsets).map(|(stats, value)| stats.gain(value)).sum(),
        }
    }

    pub(super) fn candidates(&self, lambda: i64, modes: u8, factored: bool) -> [Option<SampleOffset>; 6] {
        let optimize = |stats: OffsetStats, lo, hi, signals_sign| {
            if factored { stats.optimize_full_sao(lo, hi, lambda, signals_sign) }
            else { stats.optimize(lo, hi, 7, lambda, signals_sign) }
        };
        let band = (modes & 1 != 0).then(|| {
            let values = self.bands.map(|stats| optimize(stats, -7, 7, true));
            if factored {
                let mut gain = values[..4].iter().map(|&(_, gain)| gain).sum::<i64>();
                let (mut start, mut best_gain) = (0, gain);
                for next in 1..32 {
                    gain += values[(next + 3) & 31].1 - values[next - 1].1;
                    if gain > best_gain { (start, best_gain) = (next, gain); }
                }
                return SampleOffset::Band(start, std::array::from_fn(|i| values[(start + i) & 31].0));
            }
            let mut best = (i64::MIN, SampleOffset::None);
            for start in 0..32 {
                let options: [_; 4] = std::array::from_fn(|i| values[(start + i) & 31]);
                let gain = options.iter().map(|&(_, adjustment)| adjustment).sum::<i64>();
                if gain > best.0 {
                    best = (gain, SampleOffset::Band(start, options.map(|(value, _)| value)));
                }
            }
            best.1
        });
        let edge = |direction: usize| (modes & 2 != 0).then(|| {
            let offsets = std::array::from_fn(|i| {
                let (lo, hi) = if i < 2 { (0, 7) } else { (-7, 0) };
                optimize(self.edges[direction][i], lo, hi, false).0
            });
            SampleOffset::Edge(direction, offsets)
        });
        [Some(SampleOffset::None), band, edge(0), edge(1), edge(2), edge(3)]
    }
}

impl OffsetStats {
    pub(super) fn optimize_full_sao(self, lo: i64, hi: i64, lambda: i64, signals_sign: bool) -> (i8, i64) {
        debug_assert!(lambda >= 0);
        let sign = self.error.signum();
        if self.count == 0 || sign == 0 || sign < 0 && lo == 0 || sign > 0 && hi == 0 {
            return (0, -lambda);
        }
        let slope = 2 * self.error * sign - lambda;
        let value = |magnitude: i64| {
            let syntax = i64::from(magnitude < 7) + i64::from(signals_sign);
            magnitude * (slope - self.count * magnitude) - lambda * syntax
        };
        let mut best = (0, -lambda);
        if slope > self.count {
            // A tie belongs to the smaller magnitude. For an interior
            // magnitude, the next step helps iff slope > count * (2m + 1).
            let magnitude = ((slope - self.count - 1) / (2 * self.count) + 1).min(6);
            let score = value(magnitude);
            if score > best.1 { best = ((sign * magnitude) as i8, score); }
        }
        let endpoint = value(7);
        if endpoint > best.1 { best = ((sign * 7) as i8, endpoint); }
        best
    }
}

pub(super) struct SaoRegion<'plane, 'pixels, T> {
    pub(super) plane: &'plane Plane<'pixels, T>,
    pub(super) xy: [usize; 2],
    pub(super) side: usize,
}

impl<T: Copy + Into<i32>> SaoRegion<'_, '_, T> {
    pub(super) fn edge_class(&self, [x, y]: [usize; 2], direction: usize, sample: i16) -> Option<usize> {
        let plane = self.plane;
        let (dx, dy) = SAO_DIRECTIONS[direction];
        let neighbour = |sign| {
            let px = x.checked_add_signed(dx * sign)?;
            let py = y.checked_add_signed(dy * sign)?;
            (px < plane.stride && py < plane.rows).then(|| plane.reconstructed[py * plane.stride + px])
        };
        let class = (sample - neighbour(-1)?).signum() + (sample - neighbour(1)?).signum();
        match class {
            -2 => Some(0),
            -1 => Some(1),
            1 => Some(2),
            2 => Some(3),
            _ => None,
        }
    }

    pub(super) fn statistics(&self, modes: u8) -> SaoStatistics {
        let plane = self.plane;
        let [x, y] = self.xy;
        let mut stats = SaoStatistics::default();
        for row in y..(y + self.side).min(plane.height) {
            for col in x..(x + self.side).min(plane.width) {
                let sample = plane.reconstructed[row * plane.stride + col];
                let error = i64::from(plane.original(col, row) - i32::from(sample));
                if modes & 1 != 0 && (8..248).contains(&sample) {
                    stats.bands[usize::from(sample as u8 >> 3)].add(error, 1);
                }
                if modes & 2 != 0 {
                    for (direction, edges) in stats.edges.iter_mut().enumerate() {
                        if let Some(class) = self.edge_class([col, row], direction, sample) {
                            edges[class].add(error, 1);
                        }
                    }
                }
            }
        }
        stats
    }

    pub(super) fn statistics_rows(&self, modes: u8, _vector: bool) -> SaoStatistics {
        let plane = self.plane;
        let [x, y] = self.xy;
        let width = (x + self.side).min(plane.width);
        let height = (y + self.side).min(plane.height);
        let mut stats = SaoStatistics::default();
        if x >= width || y >= height { return stats; }
        // A constant reconstruction including the one-pixel neighbour
        // border cannot contribute to any of the four edge histograms.
        // Keep the band error even when the source itself is not flat.
        let sample = plane.reconstructed[y * plane.stride + x];
        let left = x.saturating_sub(1);
        let right = (width + 1).min(plane.stride);
        if modes & 2 != 0 && self.side <= 64
            && plane.reconstructed[y * plane.stride + width - 1] == sample
            && (y.saturating_sub(1)..(height + 1).min(plane.rows)).all(|row| {
                let start = row * plane.stride;
                plane.reconstructed[start + left..start + right] == [sample; 66][..right - left]
            })
        {
            if modes & 1 != 0 && (8..248).contains(&sample) {
                let count = ((width - x) * (height - y)) as i64;
                let mut sum = 0i64;
                for row in y..height {
                    let start = row * plane.width;
                    sum += plane.source[start + x..start + width].iter()
                        .map(|&v| i64::from(v.into())).sum::<i64>();
                }
                stats.bands[usize::from(sample as u8 >> 3)].add(sum - count * i64::from(sample), count);
            }
            return stats;
        }
        #[cfg(target_arch = "aarch64")]
        if _vector && width - x <= 64 && height - y <= 64 {
            full_sao_neon::accumulate_region(
                plane.source,
                plane.width,
                plane.reconstructed.as_slice(),
                plane.stride,
                plane.rows,
                self.xy,
                width,
                height,
                modes,
                &mut stats,
            );
            return stats;
        }
        if modes & 1 != 0 {
            for row in y..height {
                let source = &plane.source[row * plane.width + x..row * plane.width + width];
                let pixels = &plane.reconstructed[row * plane.stride + x..row * plane.stride + width];
                for (&original, &sample) in source.iter().zip(pixels) {
                    if (8..248).contains(&sample) {
                        let error = original.into() - i32::from(sample);
                        stats.bands[usize::from(sample as u8 >> 3)].add(i64::from(error), 1);
                    }
                }
            }
        }
        if modes & 2 != 0 {
            for ((dx, dy), output) in SAO_DIRECTIONS.into_iter().zip(&mut stats.edges) {
                let left = x.max(dx.unsigned_abs());
                let right = width.min(plane.stride.saturating_sub(dx.unsigned_abs()));
                let top = y.max(dy.unsigned_abs());
                let bottom = height.min(plane.rows.saturating_sub(dy.unsigned_abs()));
                if left >= right || top >= bottom { continue; }
                let mut bins = [OffsetStats::default(); 5];
                let length = right - left;
                let shift = dx + dy * plane.stride as isize;
                for row in top..bottom {
                    let middle = row * plane.stride + left;
                    let first = middle.wrapping_add_signed(-shift);
                    let last = middle.wrapping_add_signed(shift);
                    let src = row * plane.width + left;
                    let source = &plane.source[src..src + length];
                    let pixels = &plane.reconstructed[middle..middle + length];
                    let a = &plane.reconstructed[first..first + length];
                    let b = &plane.reconstructed[last..last + length];
                    for index in 0..length {
                        let (sample, original, a, b) = (pixels[index], source[index], a[index], b[index]);
                        let class = edge_column(sample, a, b);
                        bins[class].add(i64::from(original.into() - i32::from(sample)), 1);
                    }
                }
                *output = [bins[0], bins[1], bins[3], bins[4]];
            }
        }
        stats
    }

    #[cfg(r324_sao_detail)]
    pub(super) fn detail_loss(&self, offset: SampleOffset) -> i64 {
        let magnitudes = match offset {
            SampleOffset::None => return 0,
            SampleOffset::Band(_, magnitudes) | SampleOffset::Edge(_, magnitudes) => magnitudes,
        };
        if magnitudes == [0; 4] {
            return 0;
        }
        let plane = self.plane;
        let [x, y] = self.xy;
        let width = (x + self.side).min(plane.width);
        let height = (y + self.side).min(plane.height);
        let sample = |[x, y]: [usize; 2]| {
            let before = plane.reconstructed[y * plane.stride + x];
            let change = match offset {
                SampleOffset::Band(start, _) => {
                    let band = usize::from(before as u8 >> 3).wrapping_sub(start) & 31;
                    magnitudes.get(band).copied().unwrap_or(0)
                }
                SampleOffset::Edge(direction, _) => self.edge_class([x, y], direction, before)
                    .map_or(0, |class| magnitudes[class]),
                SampleOffset::None => unreachable!(),
            };
            [plane.original(x, y), i32::from(before), i32::from((before as u8).saturating_add_signed(change))]
        };
        let deficit = |source: i32, actual: i32| {
            i64::from((source.abs() - source.signum() * actual).max(0)).pow(2)
        };
        let mut loss = 0;
        for row in (y..height.saturating_sub(1)).step_by(2) {
            for col in (x..width.saturating_sub(1)).step_by(2) {
                let samples = [[col, row], [col + 1, row], [col, row + 1], [col + 1, row + 1]].map(sample);
                for [a, b] in [[0, 1], [0, 2], [1, 3], [2, 3]] {
                    let [source, before, after] = std::array::from_fn(|i| samples[a][i] - samples[b][i]);
                    loss += deficit(source, after) - deficit(source, before);
                }
            }
        }
        loss.max(0)
    }

    pub(super) fn apply(&self, output: &mut [u8], offset: SampleOffset) {
        let plane = self.plane;
        match offset {
            SampleOffset::None => {}
            SampleOffset::Band(start, offsets) => {
                if offsets == [0; 4] {
                    return;
                }
                #[cfg(target_arch = "aarch64")]
                full_sao_neon::apply_band_region(
                    output,
                    plane.stride,
                    plane.rows,
                    self.xy,
                    self.side,
                    start,
                    offsets,
                );
                #[cfg(not(target_arch = "aarch64"))]
                ChromaSaoBand { start, offsets }
                    .apply_region(output, plane.stride, plane.rows, self.xy, self.side);
            }
            SampleOffset::Edge(direction, offsets) => {
                if offsets == [0; 4] {
                    return;
                }
                #[cfg(target_arch = "aarch64")]
                full_sao_neon::apply_edge_region(
                    output,
                    plane.reconstructed.as_slice(),
                    plane.stride,
                    plane.rows,
                    self.xy,
                    self.side,
                    direction,
                    offsets,
                );
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let [x, y] = self.xy;
                    let (dx, dy) = SAO_DIRECTIONS[direction];
                    let dx_abs = dx.unsigned_abs();
                    let dy_abs = dy.unsigned_abs();
                    let left = x.max(dx_abs);
                    let right = (x + self.side).min(plane.stride).min(plane.stride.saturating_sub(dx_abs));
                    let top = y.max(dy_abs);
                    let bottom = (y + self.side).min(plane.rows).min(plane.rows.saturating_sub(dy_abs));
                    if left >= right || top >= bottom {
                        return;
                    }
                    let length = right - left;
                    let shift = dx + dy * plane.stride as isize;
                    let lut = [offsets[0], offsets[1], 0, offsets[2], offsets[3]];
                    for row in top..bottom {
                        let middle = row * plane.stride + left;
                        let first = middle.wrapping_add_signed(-shift);
                        let last = middle.wrapping_add_signed(shift);
                        let out = &mut output[middle..middle + length];
                        let pixels = &plane.reconstructed[middle..middle + length];
                        let a = &plane.reconstructed[first..first + length];
                        let b = &plane.reconstructed[last..last + length];
                        for i in 0..length {
                            let before = pixels[i];
                            let class = edge_column(before, a[i], b[i]);
                            if class != 2 {
                                out[i] = (before as u8).saturating_add_signed(lut[class]);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, r324_sao_detail))]
#[test]
fn luma_sao_penalizes_erased_source_detail() {
    let plane = Plane {
        source: &[40, 50, 40, 50, 40, 50, 40, 50], width: 4, height: 2, stride: 4, rows: 2,
        reconstructed: vec![40i16, 50, 40, 50, 40, 50, 40, 50],
    };
    let region = SaoRegion { plane: &plane, xy: [0, 0], side: 4 };
    assert_eq!(region.detail_loss(SampleOffset::None), 0);
    assert_eq!(region.detail_loss(SampleOffset::Band(5, [1, 1, 0, 0])), 0);
    assert!(region.detail_loss(SampleOffset::Edge(0, [2, 0, 0, -2])) > 0);
}

pub(super) fn edge_column(sample: i16, a: i16, b: i16) -> usize {
    let side = |other| usize::from(sample >= other) + usize::from(sample > other);
    side(a) + side(b)
}

pub(super) fn write_full_sao<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>, [merge, kind]: &mut [Context; 2], [x, y]: [usize; 2],
    offsets: [SampleOffset; 3], source: Option<SaoSource>, chroma: bool,
) {
    write_sample_offsets(cabac, [merge, kind], x, y, offsets[0], 8, source);
    if !chroma || source.is_some() {
        return;
    }
    match [offsets[1], offsets[2]] {
        [SampleOffset::None, SampleOffset::None] => cabac.bin(kind, false),
        [SampleOffset::Band(cb, first), SampleOffset::Band(cr, second)] => {
            write_chroma_sao(cabac, kind, Some([
                ChromaSaoBand { start: cb, offsets: first },
                ChromaSaoBand { start: cr, offsets: second },
            ]));
        }
        [SampleOffset::Edge(direction, first), SampleOffset::Edge(other, second)] => {
            debug_assert_eq!(direction, other);
            cabac.bin(kind, true);
            cabac.bypass(true);
            write_sao_payload(cabac, direction, first, 8, true);
            write_sao_magnitudes(cabac, second, 8);
        }
        _ => unreachable!("chroma shares the SAO type and edge direction"),
    }
}

pub(super) fn sao_prefix_and_merge_rates(
    range: u16, [mut merge, kind]: [Context; 2], [x, y]: [usize; 2], chroma: bool,
) -> ([[i64; 2]; 2], [i64; 2]) {
    let mut counter = Cabac::counter(range);
    let mut merge_bits = [0i64; 2];
    if x > 0 {
        let checkpoint = counter.count_checkpoint();
        let mut left_ctx = merge;
        counter.bin(&mut left_ctx, true);
        merge_bits[0] = counter.bits_q8(range);
        counter.resume_count(checkpoint);
        counter.bin(&mut merge, false);
    }
    if y > 0 {
        let checkpoint = counter.count_checkpoint();
        let mut above_ctx = merge;
        counter.bin(&mut above_ctx, true);
        merge_bits[1] = counter.bits_q8(range);
        counter.resume_count(checkpoint);
        counter.bin(&mut merge, false);
    }
    let checkpoint = counter.count_checkpoint();
    let prefix = std::array::from_fn(|luma| std::array::from_fn(|uv| {
        counter.resume_count(checkpoint);
        let mut context = kind;
        counter.bin(&mut context, luma != 0);
        if chroma { counter.bin(&mut context, uv != 0); }
        counter.bits_q8(range)
    }));
    (prefix, merge_bits)
}

pub(super) fn sao_prefix_rates(range: u16, contexts: [Context; 2], xy: [usize; 2], chroma: bool) -> [[i64; 2]; 2] {
    sao_prefix_and_merge_rates(range, contexts, xy, chroma).0
}

#[inline]
pub(super) fn sao_magnitude_bits(values: [i8; 4], signs: bool) -> i64 {
    let mut bits = 0i64;
    for value in values {
        let m = value.unsigned_abs();
        bits += i64::from(m) + i64::from(m < 7) + i64::from(signs && m != 0);
    }
    bits
}

#[inline]
pub(super) fn sao_luma_payload(offset: SampleOffset) -> i64 {
    match offset {
        SampleOffset::None => 0,
        SampleOffset::Band(_, values) => (sao_magnitude_bits(values, true) + 6) << 8,
        SampleOffset::Edge(_, values) => (sao_magnitude_bits(values, false) + 3) << 8,
    }
}

#[inline]
pub(super) fn sao_chroma_payload(offsets: [SampleOffset; 2]) -> i64 {
    match offsets {
        [SampleOffset::None, SampleOffset::None] => 0,
        [SampleOffset::Band(_, first), SampleOffset::Band(_, second)] => {
            (sao_magnitude_bits(first, true) + sao_magnitude_bits(second, true) + 11) << 8
        }
        [SampleOffset::Edge(_, first), SampleOffset::Edge(_, second)] => {
            (sao_magnitude_bits(first, false) + sao_magnitude_bits(second, false) + 3) << 8
        }
        _ => unreachable!("chroma shares the SAO type"),
    }
}

pub(super) struct FullSaoSelection {
    pub(super) xy: [usize; 2],
    pub(super) range: u16,
    pub(super) syntax: [Context; 2],
    pub(super) prices: [i64; 3],
    pub(super) chroma: bool,
    pub(super) modes: [u8; 2],
    pub(super) fast_rate: bool,
    pub(super) factored: bool,
    pub(super) luma: Option<SampleOffset>,
}

pub(super) fn best_sao_presence<T: Copy>(
    candidates: impl Iterator<Item = (bool, T, i64, i64)>, price: i64,
) -> [Option<(T, i64, i64)>; 2] {
    let mut best = [None; 2];
    for (enabled, sample, gain, bits) in candidates {
        let slot = &mut best[usize::from(enabled)];
        let score = gain - price * bits;
        if slot.is_none_or(|(_, old_gain, old_bits)| score > old_gain - price * old_bits) {
            *slot = Some((sample, gain, bits));
        }
    }
    best
}

impl FullSaoSelection {
    pub(super) fn choose(
        &self, stats: &[SaoStatistics; 3], neighbours: [Option<[SampleOffset; 3]>; 2],
        detail_cost: impl Fn(SampleOffset) -> i64,
    ) -> ([SampleOffset; 3], Option<SaoSource>) {
        let [y_price, cb_price, cr_price] = self.prices;
        let [cb_weight, cr_weight] = [cb_price, cr_price].map(|price| y_price * 256 / price);
        let y_gain = |offset| {
            let gain = stats[0].gain(offset);
            (gain >= 0).then(|| 256 * (gain - detail_cost(offset)))
        };
        let [luma_modes, chroma_modes] = self.modes;
        let luma = self.luma.map_or_else(|| stats[0].candidates(y_price, luma_modes, self.factored), |offset| {
            [Some(offset), None, None, None, None, None]
        }).map(|candidate| {
            let offset = candidate?;
            Some((offset, y_gain(offset)?))
        });
        let uv = if self.chroma {
            let cb = stats[1].candidates(cb_price, chroma_modes, self.factored);
            let cr = stats[2].candidates(cr_price, chroma_modes, self.factored);
            std::array::from_fn(|i| Some([cb[i]?, cr[i]?]))
        } else {
            [Some([SampleOffset::None; 2]), None, None, None, None, None]
        };
        let mut best = (i64::MIN, [SampleOffset::None; 3], None);
        let mut accept = |offsets, merge, gain: i64, bits: i64| {
            let score = gain - y_price * bits;
            if score > best.0 {
                best = (score, offsets, merge);
            }
        };
        let count = |offsets, merge| {
            let mut counter = Cabac::counter(self.range);
            let mut syntax = self.syntax;
            write_full_sao(&mut counter, &mut syntax, self.xy, offsets, merge, self.chroma);
            counter.bits_q8(self.range)
        };
        let chroma_gain = |[cb, cr]: [SampleOffset; 2]| {
            let (cb, cr) = (stats[1].gain(cb), stats[2].gain(cr));
            (cb >= 0 && cr >= 0).then_some(cb * cb_weight + cr * cr_weight)
        };
        let merge_rates = if self.fast_rate && self.factored {
            let (prefix, merge_rates) = sao_prefix_and_merge_rates(self.range, self.syntax, self.xy, self.chroma);
            let y = best_sao_presence(luma.into_iter().flatten().map(|(offset, gain)| {
                (offset != SampleOffset::None, offset, gain, sao_luma_payload(offset))
            }), y_price);
            let uv = best_sao_presence(uv.into_iter().flatten().filter_map(|pair| {
                Some((pair[0] != SampleOffset::None, pair, chroma_gain(pair)?, sao_chroma_payload(pair)))
            }), y_price);
            // The CABAC prefix depends only on the two presence flags.
            // Absent is first in the original search, including score ties.
            for (i, choice) in y.into_iter().enumerate() {
                let Some((y, y_gain, y_bits)) = choice else { continue; };
                for (j, choice) in uv.into_iter().enumerate() {
                    if let Some(([cb, cr], uv_gain, uv_bits)) = choice {
                        accept([y, cb, cr], None, y_gain + uv_gain, prefix[i][j] + y_bits + uv_bits);
                    }
                }
            }
            Some(merge_rates)
        } else if self.fast_rate {
            let (prefix, merge_rates) = sao_prefix_and_merge_rates(self.range, self.syntax, self.xy, self.chroma);
            let uv = uv.map(|candidate| {
                let pair = candidate?;
                Some((pair, chroma_gain(pair)?, sao_chroma_payload(pair)))
            });
            for (luma, y_gain) in luma.into_iter().flatten() {
                let y_cost = sao_luma_payload(luma);
                let prices = prefix[usize::from(luma != SampleOffset::None)];
                for ([cb, cr], uv_gain, uv_cost) in uv.into_iter().flatten() {
                    let bits = prices[usize::from(cb != SampleOffset::None)] + y_cost + uv_cost;
                    accept([luma, cb, cr], None, y_gain + uv_gain, bits);
                }
            }
            Some(merge_rates)
        } else {
            for (luma, y_gain) in luma.into_iter().flatten() {
                for pair @ [cb, cr] in uv.into_iter().flatten() {
                    if let Some(uv_gain) = chroma_gain(pair) {
                        let offsets = [luma, cb, cr];
                        accept(offsets, None, y_gain + uv_gain, count(offsets, None));
                    }
                }
            }
            None
        };
        for (index, (offsets, source)) in neighbours.into_iter().zip([SaoSource::Left, SaoSource::Above]).enumerate() {
            let Some(offsets) = offsets.filter(|offsets| self.luma.is_none_or(|y| offsets[0] == y)) else { continue; };
            let merge = Some(source);
            let [y, cb, cr] = offsets;
            if let (Some(y_gain), Some(uv_gain)) = (y_gain(y), chroma_gain([cb, cr])) {
                let bits = merge_rates.map_or_else(|| count(offsets, merge), |rates| rates[index]);
                accept(offsets, merge, y_gain + uv_gain, bits);
            }
        }
        let (_, offsets, merge) = best;
        debug_assert!(self.luma.is_none_or(|y| offsets[0] == y));
        (offsets, merge)
    }
}

impl WideSaoPicture {
    pub(super) fn rewrite_full_wpp<T: Copy + Into<i32>>(
        &self, header_prefix: Bits, kind: u8, record: &[u8], planes: &[Plane<'_, T>; 3],
        decoded: &mut [Vec<u8>; 3], side: usize, policy: FullSaoPolicy, poc: u8,
    ) -> Result<Vec<u8>, WriteError> {
        let _phase = EncodePhase::begin("sao", poc);
        let chroma = policy.rates[1] != 0;
        let prices = |rates: [i64; 3]| rates.map(|rate| (self.lambda * rate / 100).max(1));
        let actual_prices = prices(policy.rates);
        let columns = planes[0].stride.div_ceil(side);
        let rows = planes[0].rows.div_ceil(side);
        let mut above = vec![[SampleOffset::None; 3]; columns];
        let mut syntax = self.syntax;
        let mut saved_syntax = self.syntax;
        let mut original = policy.luma_reference.map(|(rates, modes)| {
            (prices(rates), modes, Cabac::counter(510), self.syntax, self.syntax, above.clone())
        });
        let modes = policy.luma_reference.map_or(policy.modes, |(_, modes)| {
            [policy.modes[0] | modes[0], policy.modes[1] | modes[1]]
        });
        let mut mode_counts = [[0usize; 3]; 3];
        let mut merges = 0;
        let kernel = if policy.fast_kernel { 3 } else { full_sao_kernel() };
        let vector = if policy.fast_kernel { cfg!(target_arch = "aarch64") } else { vector_sao_statistics() };
        let factored = if policy.fast_kernel { cfg!(r290_sao_search) } else { factored_sao_search() };
        #[cfg(r324_sao_detail)]
        let detail_weight = sao_detail_weight(poc, policy.modes[0]);
        let mut substreams = Vec::with_capacity(rows);
        let mut row_bits = Bits::default();
        let mut cabac = Cabac::new(&mut row_bits);
        for &(xy @ [x, y], ref decisions) in &self.roots {
            let column = x / side;
            let row = y / side;
            if column == 0 && row > 0 {
                syntax = if columns >= 2 { saved_syntax } else { self.syntax };
                if let Some((_, _, counter, orig_syntax, orig_saved, _)) = &mut original {
                    *counter = Cabac::counter(510);
                    *orig_syntax = if columns >= 2 { *orig_saved } else { self.syntax };
                }
            }
            let regions: [_; 3] = std::array::from_fn(|component| {
                let shift = usize::from(component != 0);
                SaoRegion { plane: &planes[component], xy: xy.map(|p| p >> shift), side: side >> shift }
            });
            let stats: [_; 3] = std::array::from_fn(|component| {
                let modes = modes[usize::from(component != 0)];
                if component != 0 && !chroma { SaoStatistics::default() }
                else if kernel & 1 != 0 { regions[component].statistics_rows(modes, vector) }
                else { regions[component].statistics(modes) }
            });
            let neighbours = |row: &[[SampleOffset; 3]]| {
                [column.checked_sub(1).map(|left| row[left]), (y != 0).then(|| row[column])]
            };
            let last_col = column + 1 == columns;
            let last = last_col && row + 1 == rows;
            let bins = &record[decisions.clone()];
            let selection = FullSaoSelection {
                xy, range: cabac.range(), syntax, chroma, prices: actual_prices,
                modes: policy.modes, fast_rate: kernel & 2 != 0, factored, luma: None,
            };
            let luma = original.as_mut().map(|(prices, modes, counter, syntax, orig_saved, row_arr)| {
                let prior = FullSaoSelection {
                    range: counter.range(), syntax: *syntax, prices: *prices, modes: *modes, ..selection
                };
                let (offsets, merge) = prior.choose(&stats, neighbours(row_arr), |_| 0);
                row_arr[column] = offsets;
                write_full_sao(counter, syntax, xy, offsets, merge, chroma);
                if column == 1 {
                    *orig_saved = *syntax;
                }
                offsets[0]
            });
            let detail_cost = |_offset| {
                #[cfg(r324_sao_detail)]
                if detail_weight != 0 {
                    return regions[0].detail_loss(_offset) * detail_weight / 100;
                }
                0
            };
            let (offsets, merge) = FullSaoSelection { luma, ..selection }
                .choose(&stats, neighbours(&above), detail_cost);
            above[column] = offsets;
            write_full_sao(&mut cabac, &mut syntax, xy, offsets, merge, chroma);
            if column == 1 {
                saved_syntax = syntax;
            }
            for (i, offset) in offsets.into_iter().enumerate() {
                regions[i].apply(&mut decoded[i], offset);
                if policy.trace {
                    let mode = match offset { SampleOffset::None => 0, SampleOffset::Band(..) => 1, SampleOffset::Edge(..) => 2 };
                    mode_counts[i][mode] += 1;
                }
            }
            merges += usize::from(merge.is_some());
            let shared = original.as_mut().is_some_and(|(_, _, counter, _, _, _)| {
                counter.shares_replay_range(cabac.range(), bins)
            });
            cabac.replay_decisions(bins);
            if let Some((_, _, counter, _, _, _)) = &mut original {
                if shared { counter.adopt_replayed_range(cabac.range()); }
                counter.terminate(last);
            }
            cabac.terminate(last);
            if last_col {
                if !last {
                    cabac.terminate(true);
                }
                cabac.finish();
                row_bits.align();
                substreams.push(std::mem::take(&mut row_bits.bytes));
                row_bits = Bits::default();
                cabac = Cabac::new(&mut row_bits);
            }
        }
        if policy.trace {
            eprintln!("R251_SAO\t{poc}\t{side}\t{mode_counts:?}\t{merges}");
        }
        picture_sample_wpp(header_prefix, &substreams, kind)
    }

    pub(super) fn rewrite_full<T: Copy + Into<i32>>(
        &self, header: &[u8], kind: u8, record: &[u8], planes: &[Plane<'_, T>; 3],
        decoded: &mut [Vec<u8>; 3], side: usize, policy: FullSaoPolicy, poc: u8,
    ) -> Result<Vec<u8>, WriteError> {
        let _phase = EncodePhase::begin("sao", poc);
        let mut output = Bits::default();
        output.bytes.reserve(header.len() + record.len() / 6 + 64);
        output.bytes.extend_from_slice(header);
        let mut cabac = Cabac::new(&mut output);
        let mut syntax = self.syntax;
        let chroma = policy.rates[1] != 0;
        let prices = |rates: [i64; 3]| rates.map(|rate| (self.lambda * rate / 100).max(1));
        let actual_prices = prices(policy.rates);
        let columns = planes[0].stride.div_ceil(side);
        let mut above = vec![[SampleOffset::None; 3]; columns];
        let mut original = policy.luma_reference.map(|(rates, modes)| {
            (prices(rates), modes, Cabac::counter(510), self.syntax, above.clone())
        });
        let modes = policy.luma_reference.map_or(policy.modes, |(_, modes)| {
            [policy.modes[0] | modes[0], policy.modes[1] | modes[1]]
        });
        let mut mode_counts = [[0usize; 3]; 3];
        let mut merges = 0;
        let kernel = if policy.fast_kernel { 3 } else { full_sao_kernel() };
        let vector = if policy.fast_kernel { cfg!(target_arch = "aarch64") } else { vector_sao_statistics() };
        let factored = if policy.fast_kernel { cfg!(r290_sao_search) } else { factored_sao_search() };
        #[cfg(r324_sao_detail)]
        let detail_weight = sao_detail_weight(poc, policy.modes[0]);
        for &(xy @ [x, y], ref decisions) in &self.roots {
            let regions: [_; 3] = std::array::from_fn(|component| {
                let shift = usize::from(component != 0);
                SaoRegion { plane: &planes[component], xy: xy.map(|p| p >> shift), side: side >> shift }
            });
            let stats: [_; 3] = std::array::from_fn(|component| {
                let modes = modes[usize::from(component != 0)];
                if component != 0 && !chroma { SaoStatistics::default() }
                else if kernel & 1 != 0 { regions[component].statistics_rows(modes, vector) }
                else { regions[component].statistics(modes) }
            });
            let column = x / side;
            let neighbours = |row: &[[SampleOffset; 3]]| {
                [column.checked_sub(1).map(|left| row[left]), (y != 0).then(|| row[column])]
            };
            let last = x + side >= planes[0].stride && y + side >= planes[0].rows;
            let bins = &record[decisions.clone()];
            let selection = FullSaoSelection {
                xy, range: cabac.range(), syntax, chroma, prices: actual_prices,
                modes: policy.modes, fast_rate: kernel & 2 != 0, factored, luma: None,
            };
            let luma = original.as_mut().map(|(prices, modes, counter, syntax, row)| {
                // Replay the old SAO sequence and coded-tree ranges on the
                // same pre-filter raster. The new stream can choose different
                // chroma offsets as long as its luma offset stays identical.
                let prior = FullSaoSelection {
                    range: counter.range(), syntax: *syntax, prices: *prices, modes: *modes, ..selection
                };
                let (offsets, merge) = prior.choose(&stats, neighbours(row), |_| 0);
                row[column] = offsets;
                write_full_sao(counter, syntax, xy, offsets, merge, chroma);
                offsets[0]
            });
            let detail_cost = |_offset| {
                #[cfg(r324_sao_detail)]
                if detail_weight != 0 {
                    return regions[0].detail_loss(_offset) * detail_weight / 100;
                }
                0
            };
            let (offsets, merge) = FullSaoSelection { luma, ..selection }
                .choose(&stats, neighbours(&above), detail_cost);
            above[column] = offsets;
            write_full_sao(&mut cabac, &mut syntax, xy, offsets, merge, chroma);
            for (i, offset) in offsets.into_iter().enumerate() {
                regions[i].apply(&mut decoded[i], offset);
                if policy.trace {
                    let mode = match offset { SampleOffset::None => 0, SampleOffset::Band(..) => 1, SampleOffset::Edge(..) => 2 };
                    mode_counts[i][mode] += 1;
                }
            }
            merges += usize::from(merge.is_some());
            let shared = original.as_mut().is_some_and(|(_, _, counter, _, _)| {
                counter.shares_replay_range(cabac.range(), bins)
            });
            cabac.replay_decisions(bins);
            if let Some((_, _, counter, _, _)) = &mut original {
                if shared { counter.adopt_replayed_range(cabac.range()); }
                counter.terminate(last);
            }
            cabac.terminate(last);
        }
        cabac.finish();
        if policy.trace {
            eprintln!("R251_SAO\t{poc}\t{side}\t{mode_counts:?}\t{merges}");
        }
        picture_sample(output, kind)
    }
}
