use super::*;

#[derive(Clone, Copy)]
pub(super) struct ContrastRate {
    pub(super) strength: i64,
    pub(super) base: i64,
    pub(super) qp_step: i8,
}

impl ContrastRate {
    pub(super) fn read(variable: &str) -> Option<(u8, Self)> {
        let raw = crate::preset::tuning_var(variable).ok()?;
        let mut fields = raw.split(',');
        let roles = fields.next()?.parse::<u8>().ok()? & 14;
        let strength = fields.next()?.parse::<i64>().ok()?.clamp(-150, 150);
        let base = fields.next()?.parse::<i64>().ok()?.clamp(60, 160);
        let qp_step = fields.next()?.parse::<i8>().ok()?.clamp(0, 2);
        fields.next().is_none().then_some((roles, Self { strength, base, qp_step }))
    }

    pub(super) fn for_role(role: u8) -> Option<Self> {
        static POLICY: OnceLock<Option<(u8, ContrastRate)>> = OnceLock::new();
        let (roles, policy) = (*POLICY.get_or_init(|| Self::read("R379_CONTRAST_RATE")))?;
        (roles & role != 0).then_some(policy)
    }

    #[cfg(r390_luma_contrast)]
    pub(super) fn for_luma_residual(role: u8) -> Option<Self> {
        static POLICY: OnceLock<Option<(u8, ContrastRate)>> = OnceLock::new();
        let (roles, mut policy) = (*POLICY.get_or_init(|| Self::read("R390_LUMA_CONTRAST")))?;
        policy.qp_step = 0;
        (roles & role != 0).then_some(policy)
    }

    pub(super) fn policies<T: Copy + Into<i32>>(self, luma: &Plane<'_, T>) -> Vec<(i64, i8)> {
        let columns = luma.stride.div_ceil(CTU);
        let rows = luma.rows.div_ceil(CTU);
        let visible = [luma.width.div_ceil(CTU), luma.height.div_ceil(CTU)];
        let mut sensitivity = vec![0i64; columns * rows];
        let mut total = 0;
        for (y, row) in sensitivity.chunks_exact_mut(columns).take(visible[1]).enumerate() {
            for (x, cell) in row.iter_mut().take(visible[0]).enumerate() {
                // Normalize each quadrant before averaging so a strong
                // edge cannot hide a smooth quadrant in the same CTU.
                *cell = CHILDREN.into_iter().map(|(dx, dy)| {
                    let variance = luma.sampled_contrast::<{ CTU / 2 }>(
                        x * CTU + dx * CTU / 2, y * CTU + dy * CTU / 2,
                    );
                    // Use half of the 8-bit SSIM contrast constant as a floor.
                    (1 << 22) / (29 + 2 * variance)
                }).sum::<i64>();
                total += *cell;
            }
        }
        let mean = total / (visible[0] * visible[1]).max(1) as i64;
        sensitivity.into_iter().map(|local| {
            if local == 0 {
                return (100, 0);
            }
            let relative_rate = 100 + (100 * mean / local - 100) * self.strength / 100;
            let price = (relative_rate * self.base / 100).clamp(55, 190);
            let shift = if relative_rate > 122 {
                self.qp_step
            } else if relative_rate < 82 {
                -self.qp_step
            } else {
                0
            };
            (price, shift)
        }).collect()
    }
}

pub(super) fn fixed_leaf_texture_threshold() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || {
        crate::preset::tuning_var("R383_LEAF_CTU_VARIANCE").ok()?.parse::<i64>().ok()
            .filter(|value| (1..=1_000).contains(value))
    })
}

pub(in crate::heic) fn retained_texture_mse_limit() -> Option<u32> {
    crate::scoped_once!(Option<u32>, || crate::preset::tuning_var("R393_RETAINED_TEXTURE_MSE").ok()
        .and_then(|value| value.parse().ok()).filter(|&mse| mse != 0))
}

pub(super) fn opening_anchor_texture_threshold() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || crate::preset::tuning_var("R395_OPENING_TEXTURE").ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| (1..=4096).contains(value)))
}

pub(super) fn reference_texture_threshold(role: u8) -> Option<i64> {
    let (roles, minimum) = (crate::scoped_once!(Option<(u8, i64)>, || {
        let text = crate::preset::tuning_var("R384_REFERENCE_CTU_VARIANCE").ok()?;
        let (mask, threshold) = text.split_once(',')?;
        let roles = mask.parse::<u8>().ok()? & 6;
        let minimum = threshold.parse::<i64>().ok()
            .filter(|value| (1..=4096).contains(value))?;
        Some((roles, minimum))
    }))?;
    (roles & role != 0).then_some(minimum)
}

pub(super) fn supports_coarser_texture_ctu<T: Copy + Into<i32>>(
    luma: &Plane<'_, T>, [x, y]: [usize; 2], minimum_variance: i64,
) -> bool {
    // Protect a smooth quadrant even when neighboring residuals are textured.
    pub(super) const HALF: usize = CTU / 2;
    CHILDREN.into_iter().all(|(dx, dy)| {
        luma.sampled_contrast::<HALF>(x + dx * HALF, y + dy * HALF) >= minimum_variance
    })
}

#[cfg(test)]
#[test]
fn fixed_leaf_quantizer_protects_the_smooth_quadrant() {
    let mut samples = [96u8; CTU * CTU];
    let reaches_minimum = |samples: &[u8]| {
        let luma = Plane {
            source: samples, width: CTU, height: CTU,
            stride: CTU, rows: CTU, reconstructed: FrameBuf::new(),
        };
        supports_coarser_texture_ctu(&luma, [0, 0], 1)
    };
    for y in 0..CTU {
        for x in CTU / 2..CTU {
            samples[y * CTU + x] = [45, 170][x / 4 % 2];
        }
    }
    assert!(!reaches_minimum(&samples));
    for y in 0..CTU {
        for x in 0..CTU / 2 {
            samples[y * CTU + x] = [45, 170][x / 4 % 2];
        }
    }
    assert!(reaches_minimum(&samples));
}

pub(in crate::heic) fn leaf_contrast_mse_limit() -> Option<u32> {
    crate::scoped_once!(Option<u32>, || crate::preset::tuning_var("R379_LEAF_MSE").ok()?.parse().ok())
}

#[cfg(test)]
#[test]
fn contrast_rate_allocates_the_extra_bits_to_smooth_blocks() {
    let mut samples = vec![96u8; 2 * CTU * CTU];
    pub(super) fn raster(data: &[u8]) -> Plane<'_, u8> {
        Plane {
            source: data, width: 2 * CTU, height: CTU,
            stride: 2 * CTU, rows: CTU, reconstructed: FrameBuf::new(),
        }
    }
    let contrast = ContrastRate { strength: 100, base: 100, qp_step: 1 };
    assert_eq!(contrast.policies(&raster(&samples)), [(100, 0); 2]);
    for y in 0..CTU {
        for x in CTU..2 * CTU {
            samples[y * 2 * CTU + x] = if (x / 4 + y / 4) % 2 == 0 { 32 } else { 224 };
        }
    }
    let rows = contrast.policies(&raster(&samples));
    assert!(rows[0].0 < 100 && rows[1].0 > 100);
    assert_eq!([rows[0].1, rows[1].1], [-1, 1]);
}

#[cfg(test)]
#[test]
fn contrast_weights_align_with_ctu_indices_in_padded_pictures() {
    let side = 3 * CTU;
    let source: Vec<u8> = (0..side * side).map(|at| (at * 29 % 251) as u8).collect();
    let picture = Plane { source: &source, width: side, height: side,
                          stride: side, rows: side, reconstructed: FrameBuf::new() };
    let policy = ContrastRate { strength: 100, base: 115, qp_step: 1 };
    let ordinary = policy.policies(&picture);
    let wide = policy.policies(&Plane { stride: 4 * CTU, rows: 4 * CTU, ..picture });
    assert_eq!((ordinary.len(), wide.len()), (9, 16));
    for y in (0..side).step_by(CTU) {
        for x in (0..side).step_by(CTU) {
            assert_eq!(ordinary[ctu_index(x, y, side)], wide[ctu_index(x, y, 4 * CTU)]);
        }
        assert_eq!(wide[ctu_index(side, y, 4 * CTU)], (100, 0));
    }
    assert_eq!(&wide[12..], &[(100, 0); 4]);
}
