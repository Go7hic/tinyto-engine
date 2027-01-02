use super::*;

#[derive(Clone, Copy)]
pub(super) struct LeafTexturePolicy {
    pub(super) luma_limit: u32,
    pub(super) all_planes_luma_limit: u32,
    pub(super) cb_margin: u32,
    pub(super) cr_margin: u32,
    pub(super) coarse_cr_limit: u32,
}

impl LeafTexturePolicy {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<LeafTexturePolicy>, || {
            let input = crate::preset::tuning_var("R372_LEAF_TEXTURE").ok()?;
            let mut fields = input.split(',');
            let luma_limit = fields.next()?.parse::<u32>().ok()?.clamp(0, 8960);
            let all_planes_luma_limit = fields.next()?.parse::<u32>().ok()?.clamp(0, 4480);
            let cb_margin = fields.next()?.parse::<u32>().ok()?.clamp(0, 4480);
            let cr_margin = fields.next()?.parse::<u32>().ok()?.clamp(0, 4480);
            let coarse_cr_limit = fields.next()?.parse::<u32>().ok()?.clamp(0, 4480);
            fields.next().is_none().then_some(Self {
                luma_limit, all_planes_luma_limit, cb_margin, cr_margin, coarse_cr_limit,
            })
        })
    }

    pub(super) fn offsets(&self, luma: u32, cb: u32, cr: u32) -> (i8, [i8; 2]) {
        if luma + cr <= self.luma_limit {
            // Keep the effective chroma QP where texture makes that
            // plane more sensitive to a coarser picture quantizer.
            let preserve_cb = cb < self.cb_margin;
            let preserve_cr = luma > self.all_planes_luma_limit
                || preserve_cb || cr < self.cr_margin;
            (1, [-i8::from(preserve_cb), -i8::from(preserve_cr)])
        } else {
            // Keep luma precision in structurally sensitive frames.
            (0, [0, if cr <= self.coarse_cr_limit { 2 } else { 1 }])
        }
    }
}

pub(super) struct TextureSummary {
    pub(super) sensitivity: u32,
    pub(super) energy: u32,
}

pub(super) fn sample_leaf_texture(plane: &[u8], [width, height]: [usize; 2]) -> Option<TextureSummary> {
    let mut inverse = 0u64;
    let mut roughness = 0u64;
    let mut windows = 0;
    for y in (4..height.saturating_sub(7)).step_by(32) {
        for x in (4..width.saturating_sub(7)).step_by(32) {
            let mut dc = 0;
            let mut squared = 0;
            for row in (y..y + 8).step_by(2) {
                for col in (x..x + 8).step_by(2) {
                    let value = u32::from(plane[row * width + col]);
                    dc += value;
                    squared += value * value;
                }
            }
            let variance = 16 * squared - dc * dc;
            // Sixteen points per window. 7491 is the 8-bit SSIM contrast
            // stabilizer scaled to the same units as the sample variance.
            inverse += u64::from((1 << 25) / (7491 + variance));
            roughness += u64::from(variance);
            windows += 1;
        }
    }
    (windows != 0).then(|| TextureSummary {
        sensitivity: (inverse / windows) as u32,
        energy: (roughness / windows) as u32,
    })
}

pub(super) fn leaf_texture_offsets(source: &[u8], size: [usize; 2]) -> Option<(i8, [i8; 2])> {
    let policy = LeafTexturePolicy::read()?;
    let luma_area = size[0] * size[1];
    let (luma, chroma) = source.split_at(luma_area);
    let luma = sample_leaf_texture(luma, size)?;
    // The calibration covers low-contrast photographic texture. Spatially
    // different frames use their existing quantizers.
    if !(350..=1_600).contains(&luma.energy) || !(3900..=4350).contains(&luma.sensitivity) {
        return None;
    }
    let chroma_area = luma_area / 4;
    let (cb, cr) = chroma.split_at(chroma_area);
    let chroma_size = [size[0] / 2, size[1] / 2];
    let cb = sample_leaf_texture(cb, chroma_size)?;
    let cr = sample_leaf_texture(cr, chroma_size)?;
    Some(policy.offsets(luma.sensitivity, cb.sensitivity, cr.sensitivity))
}

#[cfg(r391_leaf_preview_step)]
pub(super) fn leaf_preview_quantization_step([mse, structure]: [u32; 2]) -> u8 {
    let limits = (&crate::scoped_once!(Option<[u32; 2]>, || {
        let setting = crate::preset::tuning_var("R402_LEAF_COARSE_STEP").ok()?;
        if setting == "2" {
            return Some([u32::MAX; 2]);
        }
        let (mse, structure) = setting.split_once(',')?;
        Some([mse.parse().ok()?, structure.parse().ok()?])
    }));
    1 + u8::from(limits.is_some_and(|[max_mse, max_structure]| mse <= max_mse && structure <= max_structure))
}

#[cfg(r391_leaf_preview_step)]
pub(super) fn leaf_preview_allows_coarser_luma(
    source: &[u8],
    [width, height]: [usize; 2],
    [mse, structure]: [u32; 2],
    poc: u8,
) -> bool {
    let Some([max_mse, max_structure, max_sensitivity]) = crate::scoped_once!(Option<[u32; 3]>, || {
        let raw = crate::preset::tuning_var("R391_LEAF_PREVIEW_STEP").ok()?;
        let mut fields = raw.split(',');
        let limits = [
            fields.next()?.parse().ok()?,
            fields.next()?.parse().ok()?,
            fields.next()?.parse().ok()?,
        ];
        (fields.next().is_none() && !limits.contains(&0)).then_some(limits)
    }) else { return false; };
    if mse == 0 || structure == 0 || mse > max_mse || structure > max_structure {
        return false;
    }
    let Some(texture) = sample_leaf_texture(&source[..width * height], [width, height]) else {
        return false;
    };
    let allowed = texture.sensitivity <= max_sensitivity;
    if crate::preset::tuning_var_os("R391_LEAF_TRACE").is_some() {
        eprintln!("R391_LEAF\t{poc}\t{mse}\t{structure}\t{}\t{}",
            texture.sensitivity, u8::from(allowed));
    }
    allowed
}
