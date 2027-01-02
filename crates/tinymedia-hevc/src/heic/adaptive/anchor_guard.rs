use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorModeGuard {
    pub(super) local_chroma_milli: i64,
    pub(super) frame_chroma_milli: i64,
    pub(super) structure_millionths: i64,
}

impl AnchorModeGuard {
    pub(super) fn get() -> Option<Self> {
        crate::scoped_once!(Option<AnchorModeGuard>, || {
            let value = crate::preset::tuning_var("R381_ANCHOR_GUARD").ok()?;
            let mut fields = value.split(',').map(str::parse::<i64>);
            let local_chroma_milli = fields.next()?.ok()?.clamp(0, 1000);
            let frame_chroma_milli = fields.next()?.ok()?.clamp(0, local_chroma_milli);
            let structure_millionths = fields.next()?.ok()?.clamp(0, 6000);
            fields.next().is_none().then_some(Self {
                local_chroma_milli, frame_chroma_milli, structure_millionths,
            })
        })
    }

    pub(super) fn reserve_chroma(
        self,
        used: [i64; 2],
        change: [i64; 2],
        local_samples: i64,
        frame_samples_so_far: i64,
    ) -> Option<[i64; 2]> {
        let proposed = std::array::from_fn(|i| used[i] + change[i].max(0));
        let local_limit = local_samples * self.local_chroma_milli / 1000;
        let frame_limit = frame_samples_so_far * self.frame_chroma_milli / 1000;
        (change.into_iter().all(|loss| loss <= local_limit)
            && proposed.into_iter().all(|loss| loss <= frame_limit)).then_some(proposed)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn anchor_mode_guard(
        &self,
        [x, y]: [usize; 2],
        inter: &TemporalUnit,
        loss: [i64; 3],
        policy: AnchorModeGuard,
        previous: [i64; 2],
    ) -> Option<[i64; 2]> {
        let plane = &self.planes[0];
        let raster_progress = y * plane.stride + (x + CTU) * CTU;
        let reserve = policy.reserve_chroma(
            previous, [loss[1], loss[2]], (CTU * CTU / 4) as i64,
            (raster_progress / 4) as i64,
        )?;
        let old = std::array::from_fn::<_, { CTU * CTU }, _>(|i| {
            let index = (y + i / CTU) * plane.stride + x + i % CTU;
            plane.reconstructed[index] as u8
        });
        let [sum, peak] = luma_structure_loss(&plane.source_block::<CTU>(x, y), &old, &inter.samples[0]);
        let threshold = policy.structure_millionths;
        let windows = (CTU / 8).pow(2) as i64;
        (sum <= windows * threshold && peak <= 4 * threshold).then_some(reserve)
    }
}

pub(super) fn split_inter_reconstruction_reuse() -> Option<bool> {
    crate::scoped_once!(Option<bool>, || match crate::preset::tuning_var("R381_REUSE_INTER_RECON").as_deref() {
        Ok("1") => Some(false),
        Ok("trace") => Some(true),
        _ => None,
    })
}

#[cfg(test)]
#[test]
fn anchor_guard_reserves_only_positive_chroma_losses_in_each_plane() {
    let guard = AnchorModeGuard { local_chroma_milli: 200, frame_chroma_milli: 20, structure_millionths: 600 };
    assert_eq!(guard.reserve_chroma([3, 9], [9, -8], 100, 600), Some([12, 9]));
    assert_eq!(guard.reserve_chroma([3, 9], [10, -8], 100, 600), None);
    assert_eq!(guard.reserve_chroma([0, 0], [-11, 21], 100, 2000), None);
    assert_eq!(guard.reserve_chroma([3, 9], [-8, 7], 100, 1000), Some([3, 16]));
}
