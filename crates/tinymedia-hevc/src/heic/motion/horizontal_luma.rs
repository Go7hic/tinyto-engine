use super::*;

use std::sync::{Arc, OnceLock as PhaseLock};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy)]
pub(super) struct HorizontalCacheSettings {
    pub(super) phases: u8,
    pub(super) uses: u8,
    pub(super) limit: usize,
}

pub(super) static HORIZONTAL_CACHE_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(super) struct HorizontalPlane {
    pub(super) samples: Box<[i16]>,
}

impl Drop for HorizontalPlane {
    fn drop(&mut self) {
        HORIZONTAL_CACHE_BYTES.fetch_sub(std::mem::size_of_val(self.samples.as_ref()), Ordering::Relaxed);
    }
}

pub(in crate::heic) struct HorizontalLumaCache {
    pub(super) settings: HorizontalCacheSettings,
    pub(super) phases: [PhaseLock<Option<HorizontalPlane>>; 3],
}

impl HorizontalLumaCache {
    pub(in crate::heic) fn configured() -> Option<Arc<Self>> {
        static SETTINGS: PhaseLock<Option<HorizontalCacheSettings>> = PhaseLock::new();
        SETTINGS.get_or_init(|| {
            let raw = crate::preset::tuning_var("R326_LUMA_CACHE").ok()?;
            let mut fields = raw.split(',');
            let phases = match fields.next()? { "half" => 2, "all" => 7, _ => return None };
            let uses = match fields.next()? { "dense" => 1, "sparse" => 2, "both" => 3, _ => return None };
            let mib = fields.next()?.parse::<usize>().ok()?.clamp(1, 512);
            fields.next().is_none().then_some(HorizontalCacheSettings { phases, uses, limit: mib << 20 })
        }).map(Self::empty)
    }

    pub(super) fn empty(settings: HorizontalCacheSettings) -> Arc<Self> {
        Arc::new(Self { settings, phases: std::array::from_fn(|_| PhaseLock::new()) })
    }

    pub(in crate::heic) fn fresh(&self) -> Arc<Self> {
        Self::empty(self.settings)
    }

    pub(in crate::heic) fn get(
        &self, interpolation: Interpolation, plane: &[u8], stride: usize, sparse: bool,
    ) -> Option<&[i16]> {
        let usage = if sparse { 2 } else { 1 };
        if self.settings.uses & usage == 0 {
            return None;
        }
        let phase = interpolation.cached_luma_phase()?;
        if self.settings.phases & (1 << phase) == 0 {
            return None;
        }
        self.phases[phase].get_or_init(|| {
            let bytes = plane.len().checked_mul(2)?;
            HORIZONTAL_CACHE_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|&sum| sum <= self.settings.limit)
            }).ok()?;
            Some(HorizontalPlane { samples: filter_horizontal_luma(plane, stride, phase) })
        }).as_ref().map(|phase| phase.samples.as_ref())
    }
}

pub(super) fn filter_horizontal_luma(input: &[u8], stride: usize, phase: usize) -> Box<[i16]> {
    let taps = &LUMA[phase];
    #[cfg(all(target_arch = "aarch64", r200_interpolation))]
    {
        return interpolation_neon::filter_horizontal_plane(input, stride, taps);
    }
    #[cfg(not(all(target_arch = "aarch64", r200_interpolation)))]
    {
        let mut output = vec![0; input.len()].into_boxed_slice();
        for (source, target) in input.chunks_exact(stride).zip(output.chunks_exact_mut(stride)) {
            for (window, sample) in source.windows(8).zip(target) {
                *sample = window.iter().zip(taps).map(|(&s, &w)| i32::from(s) * w).sum::<i32>() as i16;
            }
        }
        output
    }
}

impl Interpolation {
    pub(super) fn cached_luma_phase(self) -> Option<usize> {
        if self.boundary.is_some() || self.filters[0].len() != 8 {
            return None;
        }
        // The private constructor selects one of LUMA's three filters.
        Some(match self.filters[0][3] { 58 => 0, 40 => 1, 17 => 2, _ => unreachable!() })
    }

    pub(in crate::heic) fn predict_cached_luma<const N: usize>(self, plane: &[i16], stride: usize) -> [[i32; N]; N] {
        #[cfg(all(target_arch = "aarch64", r200_interpolation))]
        if matches!(N, 8 | 16 | 32) {
            return interpolation_neon::predict_with_horizontal(self, plane, stride);
        }
        self.predict_cached_luma_until(plane, stride, 1, |_, _| true).unwrap()
    }

    pub(in crate::heic) fn predict_cached_luma_until<const N: usize>(
        self, plane: &[i16], stride: usize, step: usize, mut accept: impl FnMut(usize, &[i32; N]) -> bool,
    ) -> Option<[[i32; N]; N]> {
        let [x, y] = self.start.map(|at| at + step / 2);
        let vertical = self.filters[1];
        let span = (N - 1) * step + 1;
        let mut result = [[0; N]; N];
        for (dy, row) in result.iter_mut().enumerate() {
            let start = (y + dy * step) * stride + x;
            if vertical.len() == 1 {
                for (sample, &value) in row.iter_mut().zip(plane[start..start + span].iter().step_by(step)) {
                    *sample = i32::from(value);
                }
            } else {
                for (tap, &weight) in vertical.iter().enumerate() {
                    let at = start + tap * stride;
                    for (sample, &value) in row.iter_mut().zip(plane[at..at + span].iter().step_by(step)) {
                        *sample += weight * i32::from(value);
                    }
                }
                row.iter_mut().for_each(|sample| *sample >>= 6);
            }
            if !accept(dy, row) {
                return None;
            }
        }
        Some(result)
    }
}

#[cfg(test)]
#[test]
fn horizontal_luma_cache_preserves_signed_values_and_cutoffs() {
    let dimensions = [67, 64];
    let source: Vec<_> = (0..dimensions[0] * dimensions[1]).map(|i| {
        match i % 5 { 0 => 0, 1 => 255, _ => (i * 71 + i / 11 * 193) as u8 }
    }).collect();
    let check = |phase: i16, y: i16| {
        let filter = Interpolation::new([13, 14], 32, dimensions, Vector { x: phase, y }, false).unwrap();
        assert_eq!(filter.cached_luma_phase(), Some(phase as usize - 1));
        let stride = dimensions[0];
        let mapped = filter_horizontal_luma(&source, stride, phase as usize - 1);
        assert_eq!(filter.predict_cached_luma::<32>(&mapped, stride), filter.predict_internal::<32>(&source, stride));
        for step in [1, 2, 4, 8] {
            let direct = filter.predict_sparse_internal::<4>(&source, stride, step);
            let fast = filter.predict_cached_luma_until::<4>(&mapped, stride, step, |_, _| true).unwrap();
            assert_eq!(fast, direct);
            let mut calls = 0;
            let stopped = filter.predict_cached_luma_until::<4>(&mapped, stride, step, |i, row| {
                assert_eq!(*row, direct[i]);
                calls += 1;
                i < 1
            });
            assert_eq!(stopped, None);
            assert_eq!(calls, 2);
        }
    };
    for x in 1..=3 {
        for y in -4..4 {
            check(x, y);
        }
    }
    let edge = Interpolation::with_boundary([0, 0], 16, dimensions, Vector { x: -1, y: 0 }, false, 8).unwrap();
    assert_eq!(edge.cached_luma_phase(), None);
    let chroma = Interpolation::new([13, 14], 16, dimensions, Vector { x: 2, y: 0 }, true).unwrap();
    assert_eq!(chroma.cached_luma_phase(), None);
}
