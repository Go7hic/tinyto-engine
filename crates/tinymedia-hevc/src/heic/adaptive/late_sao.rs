use super::*;

use crate::heic::bits::Bits;

#[derive(Clone, Copy)]
pub(super) struct LateSaoPolicy {
    pub(super) mode: u8,
    pub(super) rate: i64,
    pub(super) local_loss: i64,
    pub(super) structure: i64,
    pub(super) picture_loss: i64,
    pub(super) deferred: bool,
    pub(super) trace: bool,
    pub(super) reference_bytes: Option<usize>,
}

impl LateSaoPolicy {
    pub(super) fn preserve_luma() -> Self {
        Self {
            mode: 0, rate: 100, local_loss: 0, structure: 1, picture_loss: 0,
            deferred: false, trace: false, reference_bytes: None,
        }
    }
}

pub(super) fn key_chroma_sao_rate() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || {
        let rate = crate::preset::tuning_var("R174_KEY_CHROMA_SAO").ok()?.parse::<i64>().ok()?;
        (rate > 0).then_some(rate.min(1600))
    })
}

pub(super) fn anchor_chroma_sao_rate(span: i32) -> Option<i64> {
    let (limits, rate) = (crate::scoped_once!(Option<([i32; 2], i64)>, || {
        let value = crate::preset::tuning_var("R186_CHROMA_SAO").ok()?;
        let mut fields = value.split(',');
        let first = fields.next()?.parse::<i32>().ok()?;
        let last = fields.next()?.parse::<i32>().ok()?;
        let rate = fields.next()?.parse::<i64>().ok()?.clamp(10, 1600);
        (fields.next().is_none() && 1 <= first && first <= last && last <= 32)
            .then_some(([first, last], rate))
    }))?;
    (limits[0]..=limits[1]).contains(&span).then_some(rate)
}

pub(super) fn late_p_sao_span(distance: i32) -> bool {
    (&crate::scoped_once!(Option<(i32, i32)>, || {
        let value = crate::preset::tuning_var("R153_P_SAO_SPAN").ok()?;
        let (start, end) = value.split_once(',')?;
        let [start, end] = [start.parse::<i32>().ok()?, end.parse::<i32>().ok()?];
        (1 <= start && start <= end).then_some((start, end))
    })).is_none_or(|(start, end)| (start..=end).contains(&distance))
}

pub(super) fn late_sao_policy(role: u8) -> Option<LateSaoPolicy> {
    type Setting = (u8, LateSaoPolicy);
    if !cfg!(r148_record_bins) {
        return None;
    }
    if let Some((_, policy)) = (&crate::scoped_once!(Option<Setting>, || {
        let raw = crate::preset::tuning_var("R150_REFERENCE_SAO").ok()?;
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 6;
        let mut number = |max: i64| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(0, max));
        Some((roles, LateSaoPolicy {
            mode: 2,
            rate: number(1600)?.max(1),
            local_loss: 0,
            structure: number(50)?.max(1),
            picture_loss: 0,
            deferred: false,
            trace: crate::preset::tuning_var("R148_SAO_TRACE").as_deref() == Ok("1"),
            reference_bytes: Some(number(8192)? as usize),
        }))
    })).filter(|(roles, _)| roles & role != 0) {
        return Some(policy);
    }
    (&crate::scoped_once!(Option<Setting>, || {
            let raw = crate::preset::tuning_var("R148_SAO").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let mode = fields.next()?.parse::<u8>().ok()?.min(2);
            let mut number = |max: i64| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(0, max));
            Some((
                roles,
                LateSaoPolicy {
                    mode,
                    rate: number(1600)?.max(1),
                    local_loss: number(1000)?,
                    structure: number(50)?.max(1),
                    picture_loss: number(200)?,
                    deferred: mode == 2 && crate::preset::tuning_var("R148_SAO_DEFER").as_deref() == Ok("1"),
                    trace: crate::preset::tuning_var("R148_SAO_TRACE").as_deref() == Ok("1"),
                    reference_bytes: None,
                },
            ))
        }))
        .filter(|(roles, _)| roles & role != 0)
        .map(|(_, policy)| policy)
}

pub(super) struct LateSaoCtu {
    pub(super) records_start: usize,
    pub(super) records_end: usize,
    pub(super) initial: (SampleOffset, Option<SaoSource>),
    pub(super) lambda: i64,
}

pub(super) struct LateSaoPicture {
    pub(super) header_bytes: usize,
    pub(super) syntax: [Context; 2],
    pub(super) policy: LateSaoPolicy,
    pub(super) chroma_rate: Option<i64>,
    pub(super) ctus: Vec<LateSaoCtu>,
}

pub(super) type SaoOffsets = Vec<(usize, usize, SampleOffset)>;
pub(super) type ChromaSaoOffsets = Vec<([usize; 2], [ChromaSaoBand; 2])>;

impl LateSaoPicture {
    pub(super) fn choose<T: Copy + Into<i32>>(
        &self,
        slice: &Bits,
        kind: u8,
        record: &[u8],
        planes: &[Plane<'_, T>; 3],
        decoded: &[Vec<u8>; 3],
        poc: u8,
        coalesced: Option<(&[u8], &[[usize; 2]])>,
    ) -> Result<Option<(Vec<u8>, SaoOffsets, ChromaSaoOffsets)>, WriteError> {
        let plane = &planes[0];
        let [width, height] = [plane.stride, plane.rows];
        let columns = width.div_ceil(CTU);
        let mut row = vec![SampleOffset::None; columns];
        let mut syntax = self.syntax;
        let mut original_syntax = self.syntax;
        let mut final_offsets = Vec::with_capacity(self.ctus.len());
        let mut chroma_offsets = Vec::new();
        let mut chroma_row = self.chroma_rate.map(|_| vec![false; columns]);
        let mut chroma_bits = 0i64;
        let mut replacement = Bits::default();
        replacement
            .bytes
            .extend_from_slice(&slice.bytes[..self.header_bytes]);
        let mut cabac = Cabac::new(&mut replacement);
        let mut alternate = coalesced.map(|_| {
            let mut header = Bits::default();
            header.bytes.extend_from_slice(&slice.bytes[..self.header_bytes]);
            header
        });
        let mut alternate_cabac = alternate.as_mut().map(Cabac::new);
        let mut alternate_syntax = self.syntax;
        let mut used_error = 0;
        let mut changed = 0;
        let mut rate = [0i64; 2];
        let mut estimated = [0u32; 2];
        let max_error = (plane.width * plane.height) as i64 * self.policy.picture_loss / 1000;
        for (i, ctu) in self.ctus.iter().enumerate() {
            let [x, y] = [i % columns * CTU, i / columns * CTU];
            let range = cabac.range();
            let neighbours = [
                (x > 0).then(|| row[(i % columns) - 1]),
                (y > 0).then(|| row[i % columns]),
            ];
            let (mut selected, error) = if self.policy.mode == 0 {
                (ctu.initial, 0)
            } else {
                let search = SaoSearch {
                    plane,
                    xy: [x, y],
                    neighbours,
                    policy: self.policy,
                    range,
                    syntax,
                    lambda: (ctu.lambda * self.policy.rate / 100).max(1),
                    allowance: max_error - used_error,
                };
                search.find(ctu.initial.0)
            };
            used_error += error;
            if self.policy.trace {
                changed += usize::from(selected.0 != ctu.initial.0);
                estimated[0] += u32::from(ctu.initial.1.is_some());
                estimated[1] += u32::from(selected.1.is_some());
                let [merge, kind] = &mut original_syntax;
                let mut count = Cabac::counter(range);
                write_sample_offsets(
                    &mut count,
                    [merge, kind],
                    x,
                    y,
                    ctu.initial.0,
                    8,
                    ctu.initial.1,
                );
                rate[0] += count.bits_q8(range);
                let [mut merge, mut kind] = syntax;
                let mut count = Cabac::counter(range);
                write_sample_offsets(
                    &mut count,
                    [&mut merge, &mut kind],
                    x,
                    y,
                    selected.0,
                    8,
                    selected.1,
                );
                rate[1] += count.bits_q8(range);
            }
            let [merge, kind] = &mut syntax;
            let chroma = self.chroma_rate.and_then(|rate| {
                let lambda = (ctu.lambda * rate / 100).max(1);
                let xy = [x / 2, y / 2];
                let results: [_; 2] = std::array::from_fn(|i| {
                    ChromaSaoBand::select(&planes[i + 1], &decoded[i + 1], xy, lambda)
                });
                let [cb, cr] = results;
                (cb.1 + cr.1 > 2 * lambda).then_some([cb.0, cr.0])
            });
            if let Some(chroma_row) = &mut chroma_row {
                let col = i % columns;
                let inherits = match selected.1 {
                    Some(SaoSource::Left) => chroma_row[col - 1],
                    Some(SaoSource::Above) => chroma_row[col],
                    None => false,
                };
                if chroma.is_some() || inherits {
                    selected.1 = None;
                }
                chroma_row[col] = chroma.is_some();
            }
            write_sample_offsets(&mut cabac, [merge, kind], x, y, selected.0, 8, selected.1);
            if self.chroma_rate.is_some() && selected.1.is_none() {
                let start = cabac.range();
                if let Some(offsets) = chroma {
                    let mut counter = Cabac::counter(start);
                    let mut copy = *kind;
                    write_chroma_sao(&mut counter, &mut copy, Some(offsets));
                    chroma_bits += counter.rounded_bits(start);
                    chroma_offsets.push(([x / 2, y / 2], offsets));
                }
                write_chroma_sao(&mut cabac, kind, chroma);
            }
            cabac.replay_decisions(&record[ctu.records_start..ctu.records_end]);
            let last = x + CTU >= width && y + CTU >= height;
            cabac.terminate(last);
            if let (Some(writer), Some((bins, ranges))) = (&mut alternate_cabac, coalesced) {
                let [merge, kind] = &mut alternate_syntax;
                write_sample_offsets(writer, [merge, kind], x, y, selected.0, 8, selected.1);
                if self.chroma_rate.is_some() && selected.1.is_none() {
                    write_chroma_sao(writer, kind, chroma);
                }
                let [start, end] = ranges[i];
                writer.replay_decisions(&bins[start..end]);
                writer.terminate(last);
            }
            row[i % columns] = selected.0;
            if selected.0 != SampleOffset::None {
                final_offsets.push((x, y, selected.0));
            }
        }
        cabac.finish();
        if let Some(writer) = alternate_cabac {
            writer.finish();
        }
        let original = picture_sample(slice.clone(), kind)?;
        let mut candidate = picture_sample(replacement, kind)?;
        if self.policy.trace {
            eprintln!(
                "R148_SAO\t{poc}\t{}\t{}\t{}\t{changed}\t{used_error}\t{}\t{}\t{}\t{}",
                self.ctus.len(),
                original.len(),
                candidate.len(),
                rate[0],
                rate[1],
                estimated[0],
                estimated[1]
            );
        }
        if self.policy.mode == 0 && chroma_offsets.is_empty() {
            assert!(
                candidate == original,
                "SAO decision replay differs at POC {poc}"
            );
        }
        if self.chroma_rate.is_some()
            && (crate::preset::tuning_var("R174_KEY_SAO_TRACE").as_deref() == Ok("1")
                || crate::preset::tuning_var("R186_CHROMA_SAO_TRACE").as_deref() == Ok("1"))
        {
            eprintln!("R174_KEY_SAO\t{poc}\t{}\t{chroma_bits}\t{}\t{}",
                chroma_offsets.len(), original.len(), candidate.len());
        }
        let luma_improvement = if let Some(budget) = self.policy.reference_bytes {
            (used_error < 0 && candidate.len() <= original.len() + budget)
                || (used_error == 0 && candidate.len() < original.len())
        } else if self.policy.deferred {
            used_error < 0
        } else {
            candidate.len() < original.len()
        };
        let improve = !chroma_offsets.is_empty() || self.policy.mode != 0 && luma_improvement;
        if improve {
            if let Some(alternate) = alternate {
                let trial = picture_sample(alternate, kind)?;
                if trial.len() < candidate.len() {
                    candidate = trial;
                }
            }
        }
        Ok(improve.then_some((candidate, final_offsets, chroma_offsets)))
    }
}

#[derive(Clone, Copy)]
pub(super) struct ChromaSaoBand {
    pub(super) start: usize,
    pub(super) offsets: [i8; 4],
}

impl ChromaSaoBand {
    pub(super) fn select<T: Copy + Into<i32>>(
        plane: &Plane<'_, T>, decoded: &[u8], [x, y]: [usize; 2], lambda: i64,
    ) -> (Self, i64) {
        Self::select_region(plane, decoded, [x, y], lambda, CTU / 2)
    }

    pub(super) fn select_region<T: Copy + Into<i32>>(
        plane: &Plane<'_, T>, decoded: &[u8], [x, y]: [usize; 2], lambda: i64, side: usize,
    ) -> (Self, i64) {
        let mut bands = [OffsetStats::default(); 32];
        for row in y..(y + side).min(plane.height) {
            for col in x..(x + side).min(plane.width) {
                let sample = decoded[row * plane.stride + col];
                // Leave the extreme bands at zero so the score never
                // assumes a shift outside the reconstructed sample range.
                if (8..248).contains(&sample) {
                    let error = plane.original(col, row) - i32::from(sample);
                    bands[usize::from(sample >> 3)].add(i64::from(error), 1);
                }
            }
        }
        let choices = bands.map(|band| band.optimize(-7, 7, 7, lambda, true));
        let mut best = (Self { start: 0, offsets: [0; 4] }, -9 * lambda);
        for start in 0..32 {
            let options: [_; 4] = std::array::from_fn(|i| choices[(start + i) & 31]);
            let gain = options.iter().map(|(_, gain)| *gain).sum::<i64>() - 5 * lambda;
            if gain > best.1 {
                best = (Self { start, offsets: options.map(|(offset, _)| offset) }, gain);
            }
        }
        best
    }

    pub(super) fn apply(self, decoded: &mut [u8], stride: usize, rows: usize, [x, y]: [usize; 2]) {
        self.apply_region(decoded, stride, rows, [x, y], CTU / 2);
    }

    pub(super) fn apply_region(self, decoded: &mut [u8], stride: usize, rows: usize, [x, y]: [usize; 2], side: usize) {
        let mut bands = [0i8; 32];
        for (i, value) in self.offsets.into_iter().enumerate() {
            bands[(self.start + i) & 31] = value;
        }
        let right = (x + side).min(stride);
        for row in y..(y + side).min(rows) {
            for sample in &mut decoded[row * stride + x..row * stride + right] {
                *sample = sample.saturating_add_signed(bands[usize::from(*sample >> 3)]);
            }
        }
    }
}

pub(super) fn write_chroma_sao<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>, context: &mut Context, bands: Option<[ChromaSaoBand; 2]>,
) {
    cabac.bin(context, bands.is_some());
    if let Some(bands) = bands {
        cabac.bypass(false); // Both chroma components signal band offsets.
        for band in bands {
            write_sao_payload(cabac, band.start, band.offsets, 8, false);
        }
    }
}

pub(super) struct SaoSearch<'plane, 'pixels, T> {
    pub(super) plane: &'plane Plane<'pixels, T>,
    pub(super) xy: [usize; 2],
    pub(super) neighbours: [Option<SampleOffset>; 2],
    pub(super) policy: LateSaoPolicy,
    pub(super) range: u16,
    pub(super) syntax: [Context; 2],
    pub(super) lambda: i64,
    pub(super) allowance: i64,
}

impl<T: Copy + Into<i32>> SaoSearch<'_, '_, T> {
    pub(super) fn class(&self, [x, y]: [usize; 2], direction: usize, sample: i16) -> Option<usize> {
        let (dx, dy) = SAO_DIRECTIONS[direction];
        let plane = self.plane;
        let point = |sign| {
            let xx = x.checked_add_signed(dx * sign)?;
            let yy = y.checked_add_signed(dy * sign)?;
            if xx >= plane.stride || yy >= plane.rows {
                return None;
            }
            Some(plane.reconstructed[yy * plane.stride + xx])
        };
        let [a, b] = [point(-1)?, point(1)?];
        let n = (sample - a).signum() + (sample - b).signum();
        match n {
            -2 => Some(0),
            -1 => Some(1),
            1 => Some(2),
            2 => Some(3),
            _ => None,
        }
    }

    pub(super) fn statistics(&self, original: SampleOffset) -> ([OffsetStats; 32], [[OffsetStats; 4]; 4]) {
        let mut bands = [OffsetStats::default(); 32];
        let mut edges = [[OffsetStats::default(); 4]; 4];
        let mut need_bands = self.policy.mode >= 2;
        let mut directions = [self.policy.mode >= 2; 4];
        for offset in [Some(original), self.neighbours[0], self.neighbours[1]]
            .into_iter()
            .flatten()
        {
            match offset {
                SampleOffset::None => (),
                SampleOffset::Band(..) => need_bands = true,
                SampleOffset::Edge(direction, _) => directions[direction] = true,
            }
        }
        if !need_bands && !directions.into_iter().any(|needed| needed) {
            return (bands, edges);
        }
        let plane = self.plane;
        let [x, y] = self.xy;
        let stride = plane.stride;
        let y_end = (y + CTU).min(plane.height);
        let x_end = (x + CTU).min(plane.width);
        let recon = &plane.reconstructed;
        let interior_x = x > 0 && x_end < stride;
        let interior_y = y > 0 && y_end < plane.rows;
        let all_dirs = directions == [true; 4];
        for row in y..y_end {
            let row_base = row * stride;
            let row_interior = interior_y || (row > 0 && row + 1 < plane.rows);
            for col in x..x_end {
                let idx = row_base + col;
                let value = recon[idx];
                debug_assert!((0..=255).contains(&value));
                let error = i64::from(plane.original(col, row) - i32::from(value));
                if need_bands {
                    bands[usize::from(value as u8 >> 3)].add(error, 1);
                }
                if row_interior && (interior_x || (col > 0 && col + 1 < stride)) {
                    let mut acc = |dir: usize, a: i16, b: i16| {
                        let n = (value - a).signum() + (value - b).signum();
                        if n != 0 {
                            let bin = if n < 0 { (n + 2) as usize } else { (n + 1) as usize };
                            edges[dir][bin].add(error, 1);
                        }
                    };
                    if all_dirs {
                        acc(0, recon[idx - 1], recon[idx + 1]);
                        acc(1, recon[idx - stride], recon[idx + stride]);
                        acc(2, recon[idx - stride - 1], recon[idx + stride + 1]);
                        acc(3, recon[idx - stride + 1], recon[idx + stride - 1]);
                    } else {
                        if directions[0] { acc(0, recon[idx - 1], recon[idx + 1]); }
                        if directions[1] { acc(1, recon[idx - stride], recon[idx + stride]); }
                        if directions[2] { acc(2, recon[idx - stride - 1], recon[idx + stride + 1]); }
                        if directions[3] { acc(3, recon[idx - stride + 1], recon[idx + stride - 1]); }
                    }
                } else {
                    for (direction, st) in edges.iter_mut().enumerate() {
                        if directions[direction]
                            && let Some(bin) = self.class([col, row], direction, value)
                        {
                            st[bin].add(error, 1);
                        }
                    }
                }
            }
        }
        (bands, edges)
    }

    pub(super) fn render_into(&self, offset: SampleOffset, out: &mut [[i32; CTU]; CTU]) {
        let plane = self.plane;
        let [x, y] = self.xy;
        let stride = plane.stride;
        let recon = &plane.reconstructed;
        let max_x = plane.width - 1;
        let max_y = plane.height - 1;
        let in_bounds = x + CTU <= plane.width && y + CTU <= plane.height;
        match offset {
            SampleOffset::None => {
                for (row, dst) in out.iter_mut().enumerate() {
                    let yy = if in_bounds { y + row } else { (y + row).min(max_y) };
                    let base = yy * stride;
                    if in_bounds {
                        for (col, slot) in dst.iter_mut().enumerate() {
                            *slot = i32::from(recon[base + x + col]);
                        }
                    } else {
                        for (col, slot) in dst.iter_mut().enumerate() {
                            *slot = i32::from(recon[base + (x + col).min(max_x)]);
                        }
                    }
                }
            }
            SampleOffset::Band(start, offsets) => {
                let mut lut = [0i8; 32];
                for (i, &v) in offsets.iter().enumerate() {
                    lut[(start + i) & 31] = v;
                }
                for (row, dst) in out.iter_mut().enumerate() {
                    let yy = if in_bounds { y + row } else { (y + row).min(max_y) };
                    let base = yy * stride;
                    if in_bounds {
                        for (col, slot) in dst.iter_mut().enumerate() {
                            let v = recon[base + x + col] as u8;
                            *slot = i32::from(v.saturating_add_signed(lut[usize::from(v >> 3)]));
                        }
                    } else {
                        for (col, slot) in dst.iter_mut().enumerate() {
                            let v = recon[base + (x + col).min(max_x)] as u8;
                            *slot = i32::from(v.saturating_add_signed(lut[usize::from(v >> 3)]));
                        }
                    }
                }
            }
            SampleOffset::Edge(direction, offsets) => {
                let delta: isize = match direction {
                    0 => 1,
                    1 => stride as isize,
                    2 => stride as isize + 1,
                    _ => stride as isize - 1,
                };
                for (row, dst) in out.iter_mut().enumerate() {
                    let yy = if in_bounds { y + row } else { (y + row).min(max_y) };
                    let row_interior = yy > 0 && yy + 1 < plane.rows;
                    let base = yy * stride;
                    for (col, slot) in dst.iter_mut().enumerate() {
                        let xx = if in_bounds { x + col } else { (x + col).min(max_x) };
                        let idx = base + xx;
                        let value = recon[idx];
                        let change = if row_interior && xx > 0 && xx + 1 < stride {
                            let a = recon[idx.wrapping_add_signed(-delta)];
                            let b = recon[idx.wrapping_add_signed(delta)];
                            let n = (value - a).signum() + (value - b).signum();
                            if n == 0 {
                                0
                            } else {
                                let bin = if n < 0 { (n + 2) as usize } else { (n + 1) as usize };
                                offsets[bin]
                            }
                        } else {
                            self.class([xx, yy], direction, value).map_or(0, |i| offsets[i])
                        };
                        *slot = i32::from((value as u8).saturating_add_signed(change));
                    }
                }
            }
        }
    }

    pub(super) fn bits(&self, offset: SampleOffset, source: Option<SaoSource>) -> i64 {
        let [mut merge, mut kind] = self.syntax;
        let mut count = Cabac::counter(self.range);
        write_sample_offsets(
            &mut count,
            [&mut merge, &mut kind],
            self.xy[0],
            self.xy[1],
            offset,
            8,
            source,
        );
        count.bits_q8(self.range)
    }

    pub(super) fn find(&self, original: SampleOffset) -> ((SampleOffset, Option<SaoSource>), i64) {
        let (bands, edges) = self.statistics(original);
        let gain = |offset| match offset {
            SampleOffset::None => 0,
            SampleOffset::Band(start, values) => values
                .into_iter()
                .enumerate()
                .map(|(i, v)| bands[(start + i) & 31].gain(v))
                .sum(),
            SampleOffset::Edge(direction, values) => edges[direction]
                .into_iter()
                .zip(values)
                .map(|(stats, v)| stats.gain(v))
                .sum(),
        };
        let [x, y] = self.xy;
        let merge = |offset| {
            self.neighbours
                .into_iter()
                .zip([SaoSource::Left, SaoSource::Above])
                .find_map(|(p, src)| (p == Some(offset)).then_some(src))
        };
        let same = (original, merge(original));
        let score = |offset, source| gain(offset) * 256 - self.lambda * self.bits(offset, source);
        let mut best = [(i64::MIN, (SampleOffset::None, None)); 3];
        let mut consider = |offset, source| {
            if offset == original {
                return;
            }
            let entry = (offset, source);
            let price = score(offset, source);
            if let Some(i) = best.iter().position(|(s, _)| price > *s) {
                if best.iter().any(|&(_, c)| c == entry) {
                    return;
                }
                best.copy_within(i..2, i + 1);
                best[i] = (price, entry);
            }
        };
        consider(SampleOffset::None, merge(SampleOffset::None));
        for (candidate, src) in self
            .neighbours
            .into_iter()
            .zip([SaoSource::Left, SaoSource::Above])
        {
            if let Some(offset) = candidate {
                consider(offset, Some(src));
            }
        }
        if self.policy.mode >= 2 {
            let band = bands.map(|s| s.optimize(-7, 7, 7, self.lambda, true).0);
            for start in 0..32 {
                let values = std::array::from_fn(|i| band[(start + i) & 31]);
                if values != [0; 4] {
                    let offset = SampleOffset::Band(start, values);
                    consider(offset, merge(offset));
                }
            }
            for (direction, stats) in edges.into_iter().enumerate() {
                let values = std::array::from_fn(|i| {
                    let [a, b] = if i < 2 { [0, 7] } else { [-7, 0] };
                    stats[i].optimize(a, b, 7, self.lambda, false).0
                });
                if values != [0; 4] {
                    let offset = SampleOffset::Edge(direction, values);
                    consider(offset, merge(offset));
                }
            }
        }
        if best[0].0 <= score(same.0, same.1) {
            return (same, 0);
        }
        let source = self.plane.source_block::<CTU>(x, y);
        let mut previous = [[0i32; CTU]; CTU];
        self.render_into(original, &mut previous);
        let [w, h] = [
            (self.plane.width - x).min(CTU),
            (self.plane.height - y).min(CTU),
        ];
        let error = |a: &[[i32; CTU]; CTU]| {
            source[..h]
                .iter()
                .zip(a)
                .map(|(src, row)| {
                    src[..w]
                        .iter()
                        .zip(row)
                        .map(|(&s, &r)| i64::from(s - r).pow(2))
                        .sum::<i64>()
                })
                .sum::<i64>()
        };
        let before = error(&previous);
        let ceiling = self.allowance.min(self.policy.local_loss);
        let cost = |value, bits| value * 256 + self.lambda * bits;
        let mut incumbent = cost(before, self.bits(same.0, same.1));
        let mut result = (same, 0);
        let mut pixels = [[0i32; CTU]; CTU];
        for (trial, candidate) in best {
            if trial == i64::MIN {
                break;
            }
            self.render_into(candidate.0, &mut pixels);
            let sse = error(&pixels);
            if sse - before > ceiling {
                continue;
            }
            let price = cost(sse, self.bits(candidate.0, candidate.1));
            if price >= incumbent
                || !texture_permits(&source, &previous, &pixels, self.policy.structure, 8)
            {
                continue;
            }
            result = (candidate, sse - before);
            incumbent = price;
        }
        result
    }
}

pub(super) fn write_sao_merge<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>,
    context: &mut Context,
    x: usize,
    y: usize,
    merge: Option<SaoSource>,
) -> bool {
    if x > 0 {
        let merge_left = merge == Some(SaoSource::Left);
        cabac.bin(context, merge_left);
        if merge_left {
            return true;
        }
    }
    if y > 0 {
        let merge_above = merge == Some(SaoSource::Above);
        cabac.bin(context, merge_above);
        if merge_above {
            return true;
        }
    }
    debug_assert!(merge.is_none());
    false
}

pub(super) fn write_sample_offsets<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>,
    [merge_context, type_context]: [&mut Context; 2],
    x: usize,
    y: usize,
    offset: SampleOffset,
    depth: u8,
    merge: Option<SaoSource>,
) {
    if write_sao_merge(cabac, merge_context, x, y, merge) {
        return;
    }
    cabac.bin(type_context, offset != SampleOffset::None);
    let (index, values, edge) = match offset {
        SampleOffset::None => return,
        SampleOffset::Band(index, values) => (index, values, false),
        SampleOffset::Edge(index, values) => (index, values, true),
    };
    cabac.bypass(edge);
    write_sao_payload(cabac, index, values, depth, edge);
}

pub(super) fn write_sao_payload<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>, index: usize, values: [i8; 4], depth: u8, edge: bool,
) {
    write_sao_magnitudes(cabac, values, depth);
    if !edge {
        for value in values {
            if value != 0 {
                cabac.bypass(value < 0);
            }
        }
    }
    bypass_bits(cabac, index, if edge { 2 } else { 5 });
}

pub(super) fn write_sao_magnitudes<const COUNT: bool>(
    cabac: &mut Cabac<'_, COUNT>, values: [i8; 4], depth: u8,
) {
    let max = (1 << (depth - 5)) - 1;
    for value in values {
        let magnitude = value.unsigned_abs();
        for _ in 0..magnitude {
            cabac.bypass(true);
        }
        if magnitude < max {
            cabac.bypass(false);
        }
    }
}
