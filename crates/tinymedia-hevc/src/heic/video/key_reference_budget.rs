use super::*;

#[derive(Clone, Copy)]
pub(super) struct KeyReferenceBudget {
    pub(super) coverage: usize,
    pub(super) spacing: usize,
    pub(super) step: i8,
    pub(super) texture_weight: i64,
    pub(super) adjustment: QpAdjustment,
    pub(super) trace: bool,
}

impl KeyReferenceBudget {
    pub(super) fn configured() -> Option<Self> {
        crate::scoped_once!(Option<KeyReferenceBudget>, || Self::read("R257_KEY_DEPENDENCY", "R257_KEY_TRACE"))
    }

    pub(super) fn final_anchor() -> Option<Self> {
        static POLICY: OnceLock<Option<KeyReferenceBudget>> = OnceLock::new();
        *POLICY.get_or_init(|| {
            Self::read("R258_TERMINAL_DEPENDENCY", "R258_TERMINAL_TRACE")
                .filter(|policy| policy.adjustment == QpAdjustment::Quantizer)
        })
    }

    pub(super) fn read(setting: &str, trace: &str) -> Option<Self> {
            let value = crate::preset::tuning_var(setting).ok()?;
            let mut fields = value.split(',');
            let coverage: usize = fields.next()?.parse().ok()?;
            let spacing: usize = fields.next()?.parse().ok()?;
            let step: i8 = fields.next()?.parse().ok()?;
            let texture_weight: i64 = fields.next()?.parse().ok()?;
            let adjustment = match fields.next() {
                None => QpAdjustment::Quantizer,
                Some("rate") => QpAdjustment::BitPrice,
                _ => return None,
            };
            if !(1..=90).contains(&coverage) || !(2..=8).contains(&spacing)
                || !matches!(step, -1 | 1 | 2) || !(0..=32).contains(&texture_weight)
                || fields.next().is_some()
            {
                return None;
            }
            Some(Self {
                coverage, spacing, step, texture_weight, adjustment,
                trace: crate::preset::tuning_var(trace).as_deref() == Ok("1"),
            })
    }

    pub(super) fn offsets(&self, lumas: [&[u8]; 3], size: [usize; 2], distances: [usize; 2]) -> Option<Vec<i8>> {
        let pictures = lumas.map(|luma| ProxyPicture::new(luma, size[0], size));
        let reference = &pictures[0];
        if reference.width < PROXY_SIDE || reference.height < PROXY_SIDE {
            return None;
        }
        let [columns, rows] = size.map(|side| side.div_ceil(CTU));
        let mut use_weight = vec![0i64; columns * rows];
        let mut overlap = vec![0i64; use_weight.len()];
        let limits = [reference.width - PROXY_SIDE, reference.height - PROXY_SIDE];
        for (picture, distance, weight) in [
            (&pictures[1], distances[0], 1i64),
            (&pictures[2], distances[1], 3i64),
        ] {
            for y in (0..=limits[1]).step_by(self.spacing) {
                for x in (0..=limits[0]).step_by(self.spacing) {
                    let [x, y] = [x as i32, y as i32];
                    let patch = picture.block(x, y);
                    let intra = proxy_intra_price(picture, &patch, [x, y]);
                    let inter = proxy_match(reference, &patch, [x, y], distance, 0);
                    // Mark reference regions where a future source patch can
                    // use motion compensation instead of an intra predictor.
                    let gain = i64::from(intra.saturating_sub(inter.score + 4));
                    let value = gain * 256 / i64::from(intra);
                    let at = [x + inter.vector[0], y + inter.vector[1]];
                    for row in 0..PROXY_SIDE as i32 {
                        for col in 0..PROXY_SIDE as i32 {
                            let rx = (at[0] + col).clamp(0, reference.width as i32 - 1);
                            let ry = (at[1] + row).clamp(0, reference.height as i32 - 1);
                            let i = rx as usize * PROXY_SCALE / CTU
                                + ry as usize * PROXY_SCALE / CTU * columns;
                            use_weight[i] += weight * value;
                            overlap[i] += weight;
                        }
                    }
                }
            }
        }

        let mut ranking = (0..use_weight.len()).map(|i| {
            let y = (i / columns * CTU / PROXY_SCALE) as i32;
            let x = (i % columns * CTU / PROXY_SCALE) as i32;
            let left = reference.block(x, y);
            let right = reference.block(x + PROXY_SIDE as i32, y + PROXY_SIDE as i32);
            let activity = i64::from(proxy_intra_price(reference, &left, [x, y])
                + proxy_intra_price(reference, &right, [x + PROXY_SIDE as i32, y + PROXY_SIDE as i32]));
            let reuse = use_weight[i] / overlap[i].max(1);
            let sample_cost = if overlap[i] == 0 { 256 } else { reuse };
            let price = 128 + self.texture_weight * activity / 32;
            ((sample_cost + 16) * 1024 / price, i)
        }).collect::<Vec<_>>();
        ranking.sort_unstable();
        if self.step < 0 {
            ranking.reverse();
        }
        let chosen = ranking.len() * self.coverage / 100;
        let mut offsets = vec![0; ranking.len()];
        for &(_, i) in &ranking[..chosen] {
            offsets[i] = self.step;
        }
        if self.trace {
            eprintln!("REFERENCE_BUDGET\t{distances:?}\t{chosen}\t{}\t{}\t{}",
                      ranking.len(), use_weight.iter().sum::<i64>(), overlap.iter().sum::<i64>());
        }
        Some(offsets)
    }
}

pub(super) fn proxy_intra_price(picture: &ProxyPicture, source: &[u8; 16], [x, y]: [i32; 2]) -> u32 {
    let top = picture.block(x, y - 4);
    let left = picture.block(x - 4, y);
    let sum = (0..4).map(|i| u32::from(top[12 + i]) + u32::from(left[4 * i + 3])).sum::<u32>();
    let dc = ((sum + 4) / 8) as u8;
    [
        proxy_sad(source, std::array::from_fn(|i| top[12 + i % 4])),
        proxy_sad(source, std::array::from_fn(|i| left[i - i % 4 + 3])),
        proxy_sad(source, [dc; 16]),
    ].into_iter().min().unwrap() + 16
}
