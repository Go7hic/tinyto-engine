use super::*;

#[derive(Clone, Copy)]
pub(super) struct RetainedRegionBudget {
    pub(super) loss_limit: u64,
    pub(super) error_limit: u64,
    pub(super) repair_percent: usize,
    pub(super) coarse_percent: usize,
    pub(super) transition: u64,
}

impl RetainedRegionBudget {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<RetainedRegionBudget>, || {
            let input = crate::preset::tuning_var("R373_REFERENCE_REGIONS").ok()?;
            let mut fields = input.split(',');
            let loss_limit = fields.next()?.parse::<u64>().ok()?.clamp(1, 65_535);
            let error_limit = fields.next()?.parse::<u64>().ok()?.clamp(1, 65_535);
            let repair_percent = fields.next()?.parse::<usize>().ok()?.min(100);
            let coarse_percent = fields.next()?.parse::<usize>().ok()?.min(100);
            let transition = fields.next()?.parse::<u64>().ok()?.clamp(1, 1000);
            fields.next().is_none().then_some(Self {
                loss_limit, error_limit, repair_percent, coarse_percent, transition,
            })
        })
    }

    pub(super) fn allocate(self, size: [usize; 2], measurements: &adaptive::BPreviewMeasurements)
        -> Option<(Vec<i8>, u64, usize, i8)>
    {
        let [error, loss, _, _] = measurements.scores;
        if error == 0 || loss == 0 {
            return None;
        }
        let pressure = (u64::from(error) * 1000 / self.error_limit)
            .max(u64::from(loss) * 1000 / self.loss_limit);
        let (delta, maximum) = if pressure > 1000 {
            (-1i8, self.repair_percent)
        } else {
            (1i8, self.coarse_percent)
        };
        let deviation = pressure.abs_diff(1000).min(self.transition);
        let weights = PreviewRepair { cap: 0, influence: 100, structure: 90, transition: 0 }.weights(size, measurements)?;
        let take = weights.len() * maximum * deviation as usize / (100 * self.transition as usize);
        if take == 0 {
            return None;
        }
        let mut order: Vec<_> = weights.into_iter().enumerate()
            .map(|(pos, score)| (if delta > 0 { score } else { u32::MAX - score }, pos))
            .collect();
        if take < order.len() {
            order.select_nth_unstable(take);
        }
        let mut offsets = vec![0; order.len()];
        for &(_, position) in &order[..take] {
            offsets[position] = delta;
        }
        Some((offsets, pressure, take, delta))
    }
}
