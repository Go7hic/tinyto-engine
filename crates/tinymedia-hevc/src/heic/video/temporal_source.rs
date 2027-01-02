use super::*;

#[derive(Clone, Copy)]
pub(super) struct TemporalSourceFilter {
    pub(super) roles: u8,
    pub(super) spans: [u8; 2],
    pub(super) radius: i32,
    pub(super) difference: i16,
    pub(super) agreement: i16,
    pub(super) maximum_change: i16,
    pub(super) planes: u8,
    pub(super) past_only: bool,
    pub(super) predictor_limit: Option<i16>,
}

pub(super) struct FilterPredictor<'a> {
    pub(super) planes: [&'a [u8]; 3],
    pub(super) stride: usize,
    pub(super) limit: i16,
}

impl TemporalSourceFilter {
    pub(super) fn for_key() -> Option<Self> {
        crate::scoped_once!(Option<TemporalSourceFilter>, || {
            let raw = crate::preset::tuning_var("R244_KEY_FILTER").ok()?;
            let values: [i16; 5] = raw.split(',').map(str::parse)
                .collect::<Result<Vec<_>, _>>().ok()?.try_into().ok()?;
            let [radius, difference, agreement, maximum_change, planes] = values;
            if !(0..=16).contains(&radius) || !(1..=16).contains(&difference)
                || !(0..=12).contains(&agreement) || !(1..=4).contains(&maximum_change)
                || !(1..=7).contains(&planes)
            {
                return None;
            }
            Some(Self {
                roles: 1, spans: [0; 2], radius: i32::from(radius), difference, agreement,
                maximum_change, planes: planes as u8, past_only: false, predictor_limit: None,
            })
        })
    }

    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<TemporalSourceFilter>, || {
            let value = crate::preset::tuning_var("R230_SOURCE_FILTER").ok()?;
            let mut parts = value.split(',');
            let roles = parts.next()?.parse::<u8>().ok()? & 14;
            let first = parts.next()?.parse::<u8>().ok()?;
            let last = parts.next()?.parse::<u8>().ok()?;
            let radius = parts.next()?.parse::<i32>().ok()?;
            let difference = parts.next()?.parse::<i16>().ok()?;
            let agreement = parts.next()?.parse::<i16>().ok()?;
            let maximum_change = parts.next()?.parse::<i16>().ok()?;
            let planes = parts.next()?.parse::<u8>().ok()? & 7;
            let past_only = match parts.next()? {
                "before" => true,
                "near" => false,
                _ => return None,
            };
            if first == 0 || first > last || roles == 0 || planes == 0 || parts.next().is_some()
                || !(0..=16).contains(&radius) || !(1..=16).contains(&difference)
                || !(0..=12).contains(&agreement) || !(1..=4).contains(&maximum_change)
            {
                return None;
            }
            let predictor_limit = crate::preset::tuning_var("R230_PREDICTOR_GUARD").ok()
                .and_then(|value| value.parse::<i16>().ok()).filter(|value| (1..=16).contains(value));
            Some(Self { roles, spans: [first, last], radius, difference, agreement,
                        maximum_change, planes, past_only, predictor_limit })
        })
    }

    pub(super) fn applies(self, role: u8, span: u8) -> bool {
        self.roles & role != 0 && (self.spans[0]..=self.spans[1]).contains(&span)
    }

    pub(super) fn for_leaf(self, poc: u8) -> Option<Self> {
        let variants = (&crate::scoped_once!(Option<Vec<(u8, [i16; 5])>>, || {
            let raw = crate::preset::tuning_var("R230_LEAF_FILTERS").ok()?;
            raw.split(';').filter(|entry| !entry.is_empty()).map(|entry| {
                let (position, values) = entry.split_once('=')?;
                let position = position.parse::<u8>().ok()?;
                Some((position, parse_leaf_filter_parameters(values)?))
            }).collect()
        }));
        if let Some(variants) = variants {
            let &(_, parameters) = variants.iter().find(|(position, _)| *position == poc)?;
            return Some(self.with_leaf_parameters(parameters));
        }
        (&crate::scoped_once!(Option<Vec<u8>>, || {
            crate::preset::tuning_var("R230_LEAF_FILTER_POC").ok()
                .and_then(|raw| raw.split(',').map(str::parse).collect::<Result<_,_>>().ok())
        })).as_ref().is_none_or(|list| list.contains(&poc)).then_some(self)
    }

    pub(super) fn with_leaf_parameters(self, [radius, difference, agreement, maximum_change, planes]: [i16; 5]) -> Self {
        Self { radius: i32::from(radius), difference, agreement, maximum_change, planes: planes as u8, ..self }
    }

    pub(super) fn apply(
        self,
        [current, before, other]: [[&[u8]; 3]; 3],
        [width, height]: [usize; 2],
        poc: u8,
        role: u8,
        next: bool,
        predictor: Option<FilterPredictor<'_>>,
    ) -> [Option<Vec<u8>>; 3] {
        let mut output = std::array::from_fn(|p| {
            (self.planes & (1 << p) != 0).then(|| current[p].to_vec())
        });
        let (mut checked, mut aligned, mut accepted) = (0, 0, 0);
        let (mut points, mut initial_sad, mut aligned_sad) = (0, 0, 0);
        let mut edits = [0u64; 3];
        let mut squared_error = [0u64; 3];
        for y in (0..height).step_by(16) {
            for x in (0..width).step_by(16) {
                let size = [width, height];
                let tile = SourceTile { start: [x,y], size: [16.min(width-x),16.min(height-y)] };
                let first = tile.align(size, current[0], before[0], self.radius);
                let second = tile.align(size, current[0], other[0], self.radius);
                let count = tile.sample_count();
                points += 2 * u64::from(count);
                initial_sad += u64::from(first.initial + second.initial);
                aligned_sad += u64::from(first.error + second.error);
                checked += 1;
                aligned += usize::from(first.motion != [0;2] || second.motion != [0;2]);
                if first.error.max(second.error) > count * self.difference as u32 {
                    continue;
                }
                accepted += 1;
                for (channel, buffer) in output.iter_mut().enumerate() {
                    let Some(buffer) = buffer else { continue; };
                    let shift = usize::from(channel != 0);
                    let scale = 2 << shift;
                    let plane = [width>>shift,height>>shift];
                    let tile = SourceTile { start: tile.start.map(|v|v>>shift),
                                            size: tile.size.map(|v|v>>shift) };
                    let Some(a) = tile.shifted(plane, before[channel], first.motion, scale) else { continue; };
                    let Some(b) = tile.shifted(plane, other[channel], second.motion, scale) else { continue; };
                    for row in 0..tile.size[1] {
                        let start = (tile.start[1]+row)*plane[0]+tile.start[0];
                        for column in 0..tile.size[0] {
                            let src = i16::from(current[channel][start+column]);
                            let d = [a.at(column,row), b.at(column,row)].map(|v|i16::from(v)-src);
                            if d[0].abs().max(d[1].abs()) > self.difference
                                || d[0]*d[1] <= 0 || (d[0]-d[1]).abs() > self.agreement
                            {
                                continue;
                            }
                            let mut maximum_change = self.maximum_change;
                            if let Some(predictor) = &predictor {
                                let at = (tile.start[1]+row)*(predictor.stride>>shift)
                                    +tile.start[0]+column;
                                let residual = i16::from(predictor.planes[channel][at])-src;
                                if residual.signum() != d[0].signum() || residual.abs() > predictor.limit {
                                    continue;
                                }
                                maximum_change = maximum_change.min(residual.abs());
                            }
                            let sum = d[0]+d[1];
                            let change = sum.signum()*((sum.abs()+2)/4).min(maximum_change);
                            buffer[start+column] = (src+change) as u8;
                            edits[channel] += u64::from(change != 0);
                            squared_error[channel] += u64::from(change.unsigned_abs().pow(2));
                        }
                    }
                }
            }
        }
        for (buffer, count) in output.iter_mut().zip(edits) {
            if count == 0 { *buffer = None; }
        }
        if temporal_source_trace() {
            eprintln!("R230_FILTER\t{poc}\t{role}\t{}\t{checked}\t{aligned}\t{accepted}\t{points}\t{initial_sad}\t{aligned_sad}\t{}\t{}\t{}\t{}\t{}\t{}",
                      u8::from(next), edits[0], edits[1], edits[2],
                      squared_error[0], squared_error[1], squared_error[2]);
        }
        output
    }
}

pub(in crate::heic) fn temporal_source_trace() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R230_FILTER_TRACE").is_some())
}

pub(in crate::heic) fn temporal_source_guide() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R230_GUIDE").is_some())
}

pub(super) fn temporal_source_probe_only() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R230_FILTER_PROBE").is_some())
}

#[derive(Clone, Copy)]
pub(super) struct SourceTile {
    pub(super) start: [usize;2],
    pub(super) size: [usize;2],
}

pub(super) struct SourceAlignment {
    pub(super) motion: [i32;2],
    pub(super) error: u32,
    pub(super) initial: u32,
}

pub(super) struct ShiftedSource<'a> {
    pub(super) plane: &'a [u8],
    pub(super) origin: usize,
    pub(super) stride: usize,
    pub(super) right: usize,
    pub(super) next: usize,
    pub(super) weight: [u16;4],
    pub(super) denominator: u16,
}

impl ShiftedSource<'_> {
    #[inline(always)]
    pub(super) fn at(&self, x: usize, y: usize) -> u8 {
        let base = self.origin+y*self.stride+x;
        let start = u16::from(self.plane[base]);
        if self.right == 0 && self.next == 0 {
            return start as u8;
        }
        let w = self.weight;
        let sum = start*w[0] + u16::from(self.plane[base+self.right])*w[1]
            + u16::from(self.plane[base+self.next])*w[2]
            + u16::from(self.plane[base+self.next+self.right])*w[3];
        ((sum+self.denominator/2)/self.denominator) as u8
    }
}

impl SourceTile {
    pub(super) fn sample_offset(self) -> [usize; 2] {
        self.size.map(|side| side.min(3)-1)
    }

    pub(super) fn sample_count(self) -> u32 {
        self.size.into_iter().zip(self.sample_offset())
            .map(|(side, offset)| (side-offset).div_ceil(4) as u32).product()
    }

    pub(super) fn shifted<'a>(
        self, [width,height]: [usize;2], plane: &'a [u8], motion: [i32;2], unit: i32,
    ) -> Option<ShiftedSource<'a>> {
        let [x,y] = std::array::from_fn(|i| {
            self.start[i].checked_add_signed(motion[i].div_euclid(unit) as isize)
        });
        let [x,y] = [x?,y?];
        let [fx,fy] = motion.map(|v|v.rem_euclid(unit) as u16);
        let right = usize::from(fx != 0);
        let below = usize::from(fy != 0);
        if x+self.size[0]+right > width || y+self.size[1]+below > height {
            return None;
        }
        let unit = unit as u16;
        Some(ShiftedSource { plane, origin:y*width+x, stride:width, right,
            next: below*width, weight:[(unit-fx)*(unit-fy),fx*(unit-fy),(unit-fx)*fy,fx*fy],
            denominator:unit*unit })
    }

    pub(super) fn align(self, size: [usize;2], target: &[u8], donor: &[u8], radius: i32) -> SourceAlignment {
        let origin = self.start[1]*size[0]+self.start[0];
        let sample = self.sample_offset();
        let error = |aligned: ShiftedSource<'_>, ceiling| {
            let mut error = 0;
            for y in (sample[1]..self.size[1]).step_by(4) {
                for x in (sample[0]..self.size[0]).step_by(4) {
                    error += u32::from(target[origin+y*size[0]+x].abs_diff(aligned.at(x,y)));
                }
                if error >= ceiling { break; }
            }
            error
        };
        let initial = error(self.shifted(size, donor, [0;2], 2).unwrap(), u32::MAX);
        let mut best = SourceAlignment { motion:[0;2], error:initial, initial };
        if radius == 0 || initial <= self.sample_count() {
            return best;
        }
        let radius = 2*radius;
        let penalty = |motion: [i32;2]| (motion[0].unsigned_abs()+motion[1].unsigned_abs()).div_ceil(2);
        let offer = |best: &mut SourceAlignment, motion: [i32;2]| {
            let score = best.error+penalty(best.motion);
            let motion_cost = penalty(motion);
            if motion == best.motion || motion_cost >= score ||
                motion.iter().any(|&axis|axis.abs()>radius) { return; }
            let Some(candidate) = self.shifted(size, donor, motion, 2) else { return; };
            let sad = error(candidate, score-motion_cost);
            if sad+motion_cost < score {
                best.motion = motion;
                best.error = sad;
            }
        };
        for y in -(radius/4)..=radius/4 {
            for x in -(radius/4)..=radius/4 {
                offer(&mut best, [4*x,4*y]);
            }
        }
        for step in [2,1] {
            let [x,y] = best.motion;
            for dy in [-step,0,step] {
                for dx in [-step,0,step] {
                    offer(&mut best, [x+dx,y+dy]);
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod temporal_source_tests {
    use super::SourceTile;

    #[test]
    fn fractional_motion_at_a_partial_tile_respects_the_visible_edge() {
        let pixels = (0..72).map(|n| n as u8).collect::<Vec<_>>();
        let tile = SourceTile { start: [6, 6], size: [2, 3] };
        assert_eq!(tile.sample_count(), 1);
        let donor = tile.shifted([8, 9], &pixels, [-1, -1], 2).unwrap();
        assert_eq!(donor.at(1, 2), 67);
        assert!(tile.shifted([8,9], &pixels, [1,0], 2).is_none());
        assert!(tile.shifted([8,9], &pixels, [0,1], 2).is_none());
    }

    #[test]
    fn chroma_compensation_uses_a_quarter_sample_for_half_luma_motion() {
        let pixels = (0..64).map(|n| (n * 3) as u8).collect::<Vec<_>>();
        let tile = SourceTile { start: [2, 2], size: [2, 2] };
        let donor = tile.shifted([8,8], &pixels, [1, -1], 4).unwrap();
        assert_eq!(donor.at(0,0), 49);
        assert_eq!(donor.at(1,1), 76);
    }
}

pub(super) fn parse_leaf_filter_parameters(values: &str) -> Option<[i16; 5]> {
    let mut parts = values.split(',');
    let (radius, difference, agreement, maximum_change, planes) = (
        parts.next()?.parse().ok()?, parts.next()?.parse().ok()?, parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?, parts.next()?.parse().ok()?,
    );
    if parts.next().is_some() || !(0..=16).contains(&radius) || !(1..=16).contains(&difference)
        || !(0..=12).contains(&agreement) || !(1..=4).contains(&maximum_change)
        || !(1..=7).contains(&planes)
    {
        return None;
    }
    Some([radius, difference, agreement, maximum_change, planes])
}
