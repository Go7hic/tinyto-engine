use super::*;

/// Model used to allocate a group's local quantization budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReferenceBudgetModel {
    #[default]
    Local,
    Propagated,
}

#[derive(Clone, Copy)]
pub(super) struct ForecastRaster<'a> {
    pub(super) planes: [&'a [u8]; 3],
    pub(super) stride: usize,
    pub(super) from_bank: bool,
}

impl<'a> ForecastRaster<'a> {
    pub(super) fn live(reference: &'a Reference, stride: usize) -> Self {
        Self { planes: reference.planes(), stride, from_bank: false }
    }

    pub(super) fn for_anchor(self, picture: u8, reference: u8, size: [usize; 2]) -> Self {
        if let Some(planes) = adaptive::replay_filter_planes(picture, reference, size, 2) {
            eprintln!("FORECAST_BANK\t{picture}\t{reference}");
            Self { planes, stride: size[0], from_bank: true }
        } else {
            self
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum AnchorBudgetPrediction<'a> {
    Single,
    Compound,
    Earlier { distance: usize, raster: ForecastRaster<'a>, compound: bool },
}

#[derive(Clone, Copy)]
pub(super) struct RegionalBudgetPlan<'a> {
    pub(super) model: ReferenceBudgetModel,
    pub(super) anchor_prediction: AnchorBudgetPrediction<'a>,
    pub(super) qp: [u8; 2],
    pub(super) chroma: [[i8; 2]; 2],
}

#[derive(Clone, Copy, Default)]
pub(super) struct RegionCost {
    pub(super) rate: i64,
    pub(super) loss: [i64; 3],
}

#[derive(Clone, Copy)]
pub(super) struct CoefficientCost {
    pub(super) rate: u32,
    pub(super) error: u32,
}

pub(super) struct CoefficientCosts {
    pub(super) step: u32,
    pub(super) magnitudes: Vec<CoefficientCost>,
}

// Each table is a pure function of QP. All planes, pictures and candidates
// at the same QP can reuse it, including the two concurrent group encoders.
pub(super) fn coefficient_costs(qp: u8) -> &'static CoefficientCosts {
    static TABLES: [OnceLock<CoefficientCosts>; 52] = [const { OnceLock::new() }; 52];
    TABLES[usize::from(qp)].get_or_init(|| {
        let scale = [40, 45, 51, 57, 64, 72][usize::from(qp % 6)] << (qp / 6);
        let step = (scale + 8) / 16;
        let magnitudes = (0u32..=16 * 255).map(|magnitude| {
            let level = (magnitude * 32 / step).saturating_sub(12);
            let rate = if level < 32 {
                level * 2
            } else {
                let shift = level.ilog2();
                64 + 16 * (shift - 5) + ((level << 4) >> shift) - 16
            };
            // Parseval gives the reconstruction SSE from the coefficient
            // error. Average it with the expected error to damp the phase
            // noise from sparse patches and a nominal block quantizer.
            let reconstructed = (magnitude + step / 2) / step * step;
            let measured = 12 * magnitude.abs_diff(reconstructed).pow(2);
            let expected = (12 * magnitude * magnitude).min(step * step);
            CoefficientCost { rate, error: (measured + expected + 1) / 2 }
        }).collect();
        CoefficientCosts { step, magnitudes }
    })
}

/// In-group, three-plane rate-distortion estimates. The same motion and
/// forward transform serve the nominal QP and the two adjacent QPs.
pub(super) struct ReferenceBudget<'a> {
    pub(super) size: [usize; 2],
    pub(super) area: usize,
    pub(super) frames: &'a [&'a [u8]],
    pub(super) past: ForecastRaster<'a>,
    pub(super) costs: Vec<Option<Vec<[RegionCost; 3]>>>,
    pub(super) quantizers: [[[&'static CoefficientCosts; 3]; 3]; 2],
    pub(super) plan: RegionalBudgetPlan<'a>,
    pub(super) earlier: Option<ProxyPicture>,
}

impl<'a> ReferenceBudget<'a> {
    pub(super) fn new(
        size: [usize; 2],
        frames: &'a [&'a [u8]],
        past: ForecastRaster<'a>,
        plan: RegionalBudgetPlan<'a>,
    ) -> Self {
        let quantizers = std::array::from_fn(|role| {
            let base = plan.qp[role];
            let candidates = [base, base.saturating_sub(1), base.saturating_add(1).min(51)];
            std::array::from_fn(|plane| {
                candidates.map(|q| {
                    let q = if plane == 0 { q } else {
                        let index = i16::from(q) + i16::from(plan.chroma[role][plane - 1]);
                        crate::heic::encode::chroma_qp(index.clamp(0, 57) as u8)
                    };
                    coefficient_costs(q)
                })
            })
        });
        let earlier = match plan.anchor_prediction {
            AnchorBudgetPrediction::Earlier { raster, .. } => {
                Some(ProxyPicture::new(raster.planes[0], raster.stride, size))
            }
            _ => None,
        };
        Self {
            size,
            area: size[0] * size[1],
            frames,
            past,
            costs: vec![None; frames.len() + 1],
            quantizers,
            plan,
            earlier,
        }
    }

    pub(super) fn anchor_matches(
        &self, past: &ProxyPicture, source: &[u8; 16], pos: [i32; 2],
    ) -> [Option<ProxyMatch>; 2] {
        let first = proxy_match(past, source, pos, self.frames.len(), 0);
        let at = |image: &ProxyPicture, motion: ProxyMatch| {
            image.block(pos[0] + motion.vector[0], pos[1] + motion.vector[1])
        };
        let initial = at(past, first);
        let pair_score = |image: &ProxyPicture, other: ProxyMatch| {
            let average = average_proxy_blocks(initial, at(image, other));
            proxy_sad(source, average) + 2 + (first.score - first.error) + (other.score - other.error)
        };
        match self.plan.anchor_prediction {
            AnchorBudgetPrediction::Single => [Some(first), None],
            AnchorBudgetPrediction::Compound => {
                let mut best = ([Some(first), None], first.score);
                for [dx, dy] in [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]] {
                    let vector = [first.vector[0] + dx, first.vector[1] + dy];
                    let second = ProxyMatch {
                        frame: 0,
                        vector,
                        error: 0,
                        score: vector.iter().map(|value| value.unsigned_abs()).sum(),
                    };
                    let score = pair_score(past, second);
                    if score < best.1 {
                        best = ([Some(first), Some(second)], score);
                    }
                }
                best.0
            }
            AnchorBudgetPrediction::Earlier { distance, compound, .. } => {
                let Some(image) = &self.earlier else { return [Some(first), None]; };
                let mut second = proxy_match(image, source, pos, distance, self.frames.len() + 1);
                second.score += 6;
                let single = if second.score < first.score { second } else { first };
                if compound && pair_score(image, second) < single.score {
                    [Some(first), Some(second)]
                } else {
                    [Some(single), None]
                }
            }
        }
    }

    pub(super) fn patch(&self, picture: usize, plane: usize, [x, y]: [i32; 2]) -> Option<[u8; 16]> {
        let [x, y] = [usize::try_from(x).ok()?, usize::try_from(y).ok()?];
        let sub = usize::from(plane != 0);
        let width = self.size[0] >> sub;
        let height = self.size[1] >> sub;
        if x + 4 > width || y + 4 > height {
            return None;
        }
        let (pixels, stride) = if picture == 0 {
            (self.past.planes[plane], self.past.stride >> sub)
        } else if picture == self.frames.len() + 1 {
            let AnchorBudgetPrediction::Earlier { raster, .. } = self.plan.anchor_prediction else {
                return None;
            };
            (raster.planes[plane], raster.stride >> sub)
        } else {
            let frame = *self.frames.get(picture - 1)?;
            let chroma = self.area / 4;
            (anchor_source_planes(frame, [self.area, chroma, chroma])[plane], width)
        };
        Some(std::array::from_fn(|i| pixels[(y + i / 4) * stride + x + i % 4]))
    }

    pub(super) fn observe(
        &mut self,
        picture: usize,
        pos: [i32; 2],
        choices: [Option<ProxyMatch>; 2],
        inherited: LookaheadCredit,
    ) {
        let closing = picture == self.frames.len();
        let Some(first) = choices[0].filter(|_| closing || inherited.all != 0) else { return; };
        let quantizers = self.quantizers[usize::from(!closing)];
        let reuse = i64::from(CREDIT + inherited.useful.min(4 * CREDIT));
        let future = if self.plan.model == ReferenceBudgetModel::Propagated {
            i64::from(inherited.precision.min(4 * CREDIT))
        } else {
            0
        };
        let mut costs = [RegionCost::default(); 3];
        for (plane, tables) in quantizers.into_iter().enumerate() {
            let chroma = plane != 0;
            let offsets: &[[i32; 2]] = if chroma { &[[2, 2]] } else { &[[4, 4], [8, 8]] };
            let scale = PROXY_SCALE as i32 >> usize::from(chroma);
            for offset in offsets {
                let origin = |delta: [i32; 2]| {
                    std::array::from_fn(|i| (pos[i] + delta[i]) * scale + offset[i])
                };
                let Some(source) = self.patch(picture, plane, origin([0; 2])) else { continue; };
                let Some(first) = self.patch(first.frame, plane, origin(first.vector)) else { continue; };
                let prediction = if let Some(second) = choices[1] {
                    let Some(second) = self.patch(second.frame, plane, origin(second.vector)) else { continue; };
                    average_proxy_blocks(first, second)
                } else {
                    first
                };
                let magnitudes = proxy_transformed_magnitudes(&source, prediction);
                let normalization = if chroma {
                    // Within each chroma plane, preserve SSE. A contrast
                    // weighting here can hide a loss of aggregate PSNR.
                    256
                } else {
                    let mean = ((source.iter().map(|&p| u32::from(p)).sum::<u32>() + 8) / 16) as u8;
                    let variance = source.iter().map(|&p| u32::from(p.abs_diff(mean)).pow(2)).sum::<u32>() / 16;
                    i64::from(64 + variance)
                };
                for (cost, table) in costs.iter_mut().zip(tables) {
                    let mut energy = 0;
                    for (i, magnitude) in magnitudes.into_iter().enumerate() {
                        let entry = table.magnitudes[magnitude as usize];
                        energy += entry.error * if i == 0 && !chroma { 4 } else { 1 };
                        // Chroma samples one quarter of its plane and luma
                        // one eighth. Scale the rates to the same coverage.
                        cost.rate += i64::from(entry.rate) << usize::from(!chroma);
                    }
                    // Coefficient SSE is scaled by 12 in the lookup table.
                    // Estimate the downstream coefficient rate in 1/64 bit
                    // units against the same nominal quantizer for all trials.
                    let energy_rate = 64 * i64::from(energy) * future
                        / (12 * i64::from(tables[0].step).pow(2) * i64::from(CREDIT));
                    cost.rate += energy_rate << usize::from(!chroma);
                    cost.loss[plane] += i64::from(energy) * reuse / normalization;
                }
            }
        }
        let stride = self.size[0].div_ceil(CTU);
        let cell = ((pos[1] as usize * PROXY_SCALE) / CTU) * stride
            + (pos[0] as usize * PROXY_SCALE) / CTU;
        let tiles = self.costs[picture].get_or_insert_with(|| {
            vec![[RegionCost::default(); 3]; stride * self.size[1].div_ceil(CTU)]
        });
        let baseline = costs[0];
        for (choice, (tile, cost)) in tiles[cell].iter_mut().zip(costs).enumerate().skip(1) {
            tile.rate += cost.rate - baseline.rate;
            for (plane, total) in tile.loss.iter_mut().enumerate() {
                let loss = cost.loss[plane] - baseline.loss[plane];
                *total += if choice == 2 { loss + loss.max(0) / 4 } else { loss };
            }
        }
    }

    pub(super) fn offsets(self) -> Vec<Option<Vec<i8>>> {
        let offers = || self.costs.iter().flatten().flatten();
        let Some(prices) = choose_budget_prices(offers) else {
            return vec![None; self.costs.len()];
        };
        self.costs.into_iter().map(|tiles| {
            let offsets = tiles?.iter().map(|tile| [0, -1, 1][pick_region(tile, prices)]).collect::<Vec<_>>();
            offsets.iter().any(|&step| step != 0).then_some(offsets)
        }).collect()
    }
}

// Six additional CTU bits at one-eighth luma sampling and 64 rate units/bit.
pub(super) const REGION_SIGNAL_RATE: i64 = 48;

pub(super) fn pick_region(tile: &[RegionCost; 3], prices: [f64; 3]) -> usize {
    let cost = |i: usize| {
        (tile[i].rate + REGION_SIGNAL_RATE) as f64
            + (0..3).map(|p| prices[p] * tile[i].loss[p] as f64).sum::<f64>()
    };
    let finer = cost(1);
    let coarser = cost(2);
    if finer < 0.0 && finer <= coarser { 1 } else if coarser < 0.0 { 2 } else { 0 }
}

pub(super) fn choose_budget_prices<'a, I>(offers: impl Fn() -> I) -> Option<[f64; 3]>
where
    I: Iterator<Item = &'a [RegionCost; 3]>,
{
    let score = |prices| {
        offers().fold(RegionCost::default(), |mut total, tile| {
            let choice = pick_region(tile, prices);
            total.rate += tile[choice].rate + i64::from(choice != 0) * REGION_SIGNAL_RATE;
            for (p, loss) in total.loss.iter_mut().enumerate() {
                *loss += tile[choice].loss[p];
            }
            total
        })
    };
    let mut prices = [0.0; 3];
    let unpriced = score(prices);
    if unpriced.rate >= 0 {
        return None;
    }
    if unpriced.loss.into_iter().all(|loss| loss <= 0) {
        return Some(prices);
    }
    let mut best = None;
    let mut best_rate = 0;
    // Coordinate-wise search. Each axis is monotone with the other prices
    // fixed. Keep only plans that satisfy all three constraints jointly.
    for _ in 0..3 {
        let previous = prices;
        for plane in 0..3 {
            let mut low = 0.0;
            let mut high = prices[plane].max(1.0 / 64.0);
            prices[plane] = low;
            if score(prices).loss[plane] > 0 {
                loop {
                    prices[plane] = high;
                    if score(prices).loss[plane] <= 0 {
                        break;
                    }
                    low = high;
                    high *= 2.0;
                }
                for _ in 0..16 {
                    let middle = (low + high) * 0.5;
                    prices[plane] = middle;
                    if score(prices).loss[plane] > 0 { low = middle; } else { high = middle; }
                }
                prices[plane] = high;
            }
            let total = score(prices);
            if total.rate < best_rate && total.loss.into_iter().all(|loss| loss <= 0) {
                best = Some(prices);
                best_rate = total.rate;
            }
        }
        if prices == previous {
            break;
        }
    }
    best
}

#[cfg(test)]
#[test]
fn regional_budget_rejects_cr_loss_without_losing_safe_savings() {
    let offers = [
        [RegionCost::default(), RegionCost::default(), RegionCost { rate: -400, loss: [-15, -20, 30] }],
        [RegionCost::default(), RegionCost::default(), RegionCost { rate: -300, loss: [-10, -20, -5] }],
    ];
    let prices = choose_budget_prices(|| offers.iter()).unwrap();
    assert_eq!(offers.map(|tile| pick_region(&tile, prices)), [0, 2]);
}
