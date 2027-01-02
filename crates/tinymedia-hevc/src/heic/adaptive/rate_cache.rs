use super::*;

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const RATE_SLOTS: usize = 4096;

#[derive(Clone, Copy)]
pub(super) struct RateEntry {
    pub(super) key: u64,
    pub(super) bits: i64,
}

thread_local! {
    static RESIDUAL_RATES: RefCell<Option<Box<[RateEntry]>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RateCacheSettings {
    pub(super) levels: usize,
    pub(super) report: bool,
}

pub(super) fn rate_cache_settings() -> RateCacheSettings {
    crate::scoped_once!(RateCacheSettings, || RateCacheSettings {
        levels: crate::preset::tuning_var("R121_RATE_CACHE").ok().and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(0).min(3),
        report: crate::preset::tuning_var_os("R121_RATE_STATS").is_some(),
    })
}

pub(super) static RATE_STATS: [[AtomicU64; 5]; 4] = [const { [const { AtomicU64::new(0) }; 5] }; 4];

pub(crate) fn print_rate_stats() {
    if cfg!(r304_p_hints) && shadow_p_motion_stats() {
        print_p_motion_hint_stats();
    }
    if cfg!(r302_shortlist) && finalist_screen() == FinalistScreen::Audit {
        print_shortlist_stats();
    }
    #[cfg(r301_plane_trace)]
    print_b_finalist_stats();
    if !rate_cache_settings().report { return; }
    for (i, totals) in RATE_STATS.iter().enumerate() {
        let total: [u64; 5] = std::array::from_fn(|j| totals[j].load(Ordering::Relaxed));
        eprintln!("RATE_STATS {} {:?}", 4 << i, total);
    }
}

impl ResidualRate {
    pub(super) fn cache_key<const N: usize>(
        self, levels: &[[i32; N]; N], scan: Scan, skip: Option<bool>, hide_signs: bool,
        active: i64, only_dc: bool, maximum_levels: usize,
    ) -> Option<u64> {
        if active > 8 * maximum_levels as i64 { return None; }
        let settings = u64::from(self.qp)
            | (self.predicted as u64) << 6
            | (self.chroma as u64) << 7
            | (hide_signs as u64) << 8
            | (scan as u64) << 9
            | u64::from(N.ilog2() - 2) << 11
            | skip.map_or(0, |skip| 1 + u64::from(skip)) << 13;
        if only_dc {
            let magnitude = levels[0][0].unsigned_abs();
            return (magnitude < 64).then_some(settings | u64::from(magnitude) << 15);
        }
        let mut packed = settings;
        let mut count = 0;
        for (position, &level) in levels.iter().flatten().enumerate() {
            let magnitude = level.unsigned_abs();
            if magnitude == 0 { continue; }
            if count == maximum_levels || magnitude >= 64 { return None; }
            packed |= ((position as u64) << 6 | u64::from(magnitude)) << (15 + count * 16);
            count += 1;
        }
        Some(packed)
    }

    pub(super) fn cached_syntax_bits<const N: usize>(
        self, levels: &[[i32; N]; N], scan: Scan, skip: Option<bool>, hide_signs: bool,
        stats: CoefficientStats, only_dc: bool,
    ) -> i64 {
        let active = stats.bits;
        let settings = self.cache;
        let counter = || self.syntax_bits(levels, scan, skip, hide_signs, only_dc, stats.groups);
        let mut cached = false;
        let mut hit = false;
        let result = if settings.levels != 0 {
            if let Some(key) = self.cache_key(levels, scan, skip, hide_signs, active, only_dc, settings.levels) {
                cached = true;
                let hash = key ^ key.rotate_left(23) ^ key.rotate_left(41);
                let slot = (hash.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - RATE_SLOTS.ilog2())) as usize;
                RESIDUAL_RATES.with(|cell| {
                    let mut cache = cell.borrow_mut();
                    let entries = cache.get_or_insert_with(|| vec![RateEntry { key: 0, bits: 0 }; RATE_SLOTS].into_boxed_slice());
                    let entry = &mut entries[slot];
                    if entry.key == key {
                        hit = true;
                        entry.bits
                    } else {
                        let bits = counter();
                        *entry = RateEntry { key, bits };
                        bits
                    }
                })
            } else { counter() }
        } else { counter() };
        if settings.report {
            let stats = &RATE_STATS[(N.ilog2() - 2) as usize];
            for (stat, value) in stats.iter().zip([true, cached, hit, only_dc, hit && only_dc]) {
                stat.fetch_add(u64::from(value), Ordering::Relaxed);
            }
        }
        result
    }
}
