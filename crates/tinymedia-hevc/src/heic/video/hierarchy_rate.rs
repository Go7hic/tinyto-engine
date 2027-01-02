use super::*;

pub(super) struct SpectralHierarchyCost {
    pub(super) spans: std::ops::RangeInclusive<usize>,
    pub(super) chroma_weight: u64,
    pub(super) magnitudes: [Vec<u32>; 2],
}

impl SpectralHierarchyCost {
    pub(super) fn for_span(span: usize) -> Option<&'static Self> {
        static COST: OnceLock<Option<SpectralHierarchyCost>> = OnceLock::new();
        let model = COST.get_or_init(|| {
            let value = crate::preset::tuning_var("R249_SPECTRAL_HIERARCHY").ok()?;
            let mut fields = value.split(',');
            let first: usize = fields.next()?.parse().ok()?;
            let last: usize = fields.next()?.parse().ok()?;
            let luma_step: u32 = fields.next()?.parse().ok()?;
            let chroma_step: u32 = fields.next()?.parse().ok()?;
            let chroma_weight: u64 = fields.next()?.parse().ok()?;
            if first < 3 || last < first || last > 32 || luma_step == 0 || chroma_step == 0
                || luma_step > 256 || chroma_step > 256 || chroma_weight > 200 || fields.next().is_some()
            {
                return None;
            }
            Some(Self {
                spans: first..=last,
                chroma_weight,
                magnitudes: [luma_step, chroma_step].map(proxy_coefficient_costs),
            })
        }).as_ref()?;
        model.spans.contains(&span).then_some(model)
    }
}

pub(super) fn proxy_coefficient_costs(step: u32) -> Vec<u32> {
    let scale = step * step;
    (0u32..=16 * 255).map(|magnitude| {
        let distortion = |error: u32| (32 * error * error + scale / 2) / scale;
        let zero = distortion(magnitude);
        let level = (magnitude + step / 2) / step;
        if level == 0 {
            zero
        } else {
            let rate = 16 * (2 + level.ilog2());
            zero.min(rate + distortion(magnitude.abs_diff(level * step)))
        }
    }).collect()
}

pub(super) fn average_proxy_blocks(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8)
}

pub(super) fn proxy_transformed_magnitudes(source: &[u8; 16], prediction: [u8; 16]) -> [u32; 16] {
    let butterfly = |[a, b, c, d]: [i32; 4]| {
        let [even_sum, even_diff, odd_sum, odd_diff] = [a + c, a - c, b + d, b - d];
        [even_sum + odd_sum, even_sum - odd_sum, even_diff + odd_diff, even_diff - odd_diff]
    };
    let rows = std::array::from_fn::<_, 4, _>(|y| butterfly(std::array::from_fn(|x| {
        let i = y * 4 + x;
        i32::from(source[i]) - i32::from(prediction[i])
    })));
    let columns = std::array::from_fn::<_, 4, _>(|x| butterfly(rows.map(|row| row[x])));
    std::array::from_fn(|i| columns[i / 4][i % 4].unsigned_abs())
}

pub(super) fn proxy_spectral_cost(source: &[u8; 16], prediction: [u8; 16], costs: &[u32]) -> u32 {
    proxy_transformed_magnitudes(source, prediction).into_iter()
        .map(|level| costs[level as usize]).sum()
}

pub(super) fn proxy_chroma_plane(samples: &[u8], stride: usize, [width, height]: [usize; 2]) -> ProxyPicture {
    let mut reduced = Vec::with_capacity(width.div_ceil(2) * height.div_ceil(2));
    for y in (0..height).step_by(2) {
        let next = (y + 1).min(height - 1);
        let (first, second) = (&samples[y * stride..][..width], &samples[next * stride..][..width]);
        for x in (0..width).step_by(2) {
            let right = (x + 1).min(width - 1);
            let sum = [first[x], first[right], second[x], second[right]].map(u16::from);
            reduced.push(((sum.into_iter().sum::<u16>() + 2) >> 2) as u8);
        }
    }
    ProxyPicture { samples: reduced, width: width.div_ceil(2), height: height.div_ceil(2) }
}

impl HierarchyLookahead<'_> {
    pub(super) fn spectral_cost(&mut self, from: usize, current: usize, to: usize, reference_price: u64,
                     model: &SpectralHierarchyCost, chroma: &[[ProxyPicture; 2]]) -> u64 {
        let left = self.prepare(current, from);
        let right = self.prepare(current, to);
        let left = self.matches[left].as_ref().unwrap();
        let right = self.matches[right].as_ref().unwrap();
        let mut total = 0;
        for ((&[x, y], source), (a, b)) in self.coordinates.iter().zip(&self.patches[current]).zip(left.iter().zip(right)) {
            let luma = [a.prediction, b.prediction, average_proxy_blocks(a.prediction, b.prediction)];
            let costs = luma.map(|p| u64::from(proxy_spectral_cost(source, p, &model.magnitudes[0])));
            let mut scores = [a.motion_price, b.motion_price, a.motion_price + b.motion_price + 2]
                .map(|rate| 100 * u64::from(rate));
            for i in 0..3 {
                scores[i] += 100 * costs[i];
            }
            if model.chroma_weight != 0 {
                for c in 0..2 {
                    let sample = chroma[current][c].block(x, y);
                    let l = chroma[from][c].block(x + a.vector[0], y + a.vector[1]);
                    let r = chroma[to][c].block(x + b.vector[0], y + b.vector[1]);
                    for (i, p) in [l, r, average_proxy_blocks(l, r)].into_iter().enumerate() {
                        scores[i] += model.chroma_weight * u64::from(proxy_spectral_cost(&sample, p, &model.magnitudes[1]));
                    }
                }
            }
            total += scores.into_iter().min().unwrap() + 400;
        }
        if to - from > 2 { total * reference_price / 100 } else { total }
    }
}
