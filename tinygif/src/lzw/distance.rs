//! Shortlist distances: packed palette coordinates, or costs for a fixed source.
//!
//! Keep the scalar operation order within each lane: `(L*L + a*a) + b*b`.
//! The caller still resolves equal distances in shortlist order.

type Block = [[f32; 4]; 3];
const MAX_IDS: usize = 8192;
const PACKED_BYTES: usize = MAX_IDS * 4 * std::mem::size_of::<Block>();
const FIXED_BYTES: usize = MAX_IDS * std::mem::size_of::<[f32; 16]>();
// Both buffers may retain capacity across mode changes; include the added Vec descriptor.
pub(crate) const MAX_BYTES: u64 =
    (PACKED_BYTES + FIXED_BYTES + std::mem::size_of::<Vec<[f32; 16]>>()) as u64;

#[derive(Default)]
pub(super) struct Distances {
    rows: Vec<Block>,
    groups: usize,
    fixed: Vec<[f32; 16]>,
}

impl Distances {
    pub(super) fn prepare(
        &mut self,
        shortlist: &[u8],
        palette: &[[f32; 3]],
        k: usize,
        enabled: bool,
    ) {
        self.rows.clear();
        self.fixed.clear();
        self.groups = 0;
        if !cfg!(all(target_arch = "aarch64", target_feature = "neon"))
            || !enabled
            || !(4..=16).contains(&k)
            || shortlist.len() / k > MAX_IDS
        {
            return;
        }
        self.groups = k.div_ceil(4);
        let needed = shortlist.len() / k * self.groups;
        // Keep repeated palette-size changes within the advertised allocation bound.
        if self.rows.capacity() < needed {
            self.rows.reserve_exact(needed);
        }
        self.rows.resize(needed, [[0.0; 4]; 3]);
        for (id, symbols) in shortlist.chunks_exact(k).enumerate() {
            for (n, &symbol) in symbols.iter().enumerate() {
                // LocalWork fills only ids used by this frame. Other rows may
                // retain symbols from an older, larger palette and are never read.
                let p = palette
                    .get(usize::from(symbol))
                    .copied()
                    .unwrap_or([0.0; 3]);
                let row = &mut self.rows[id * self.groups + n / 4];
                for c in 0..3 {
                    row[c][n % 4] = p[c];
                }
            }
        }
    }

    /// Valid only when every later query has the canonical source Lab, without diffusion.
    pub(super) fn prepare_fixed(
        &mut self,
        shortlist: &[u8],
        palette: &[[f32; 3]],
        lab: &[[f32; 3]],
        k: usize,
        enabled: bool,
    ) {
        self.rows.clear();
        self.fixed.clear();
        self.groups = 0;
        if !enabled
            || !(4..=16).contains(&k)
            || lab.len() > MAX_IDS
            || shortlist.len() != lab.len() * k
        {
            return;
        }
        if self.fixed.capacity() < lab.len() {
            self.fixed.reserve_exact(lab.len());
        }
        self.fixed.resize(lab.len(), [0.0; 16]);
        for (id, symbols) in shortlist.chunks_exact(k).enumerate() {
            let v = lab[id].map(|value| value + 0.0);
            for (n, &symbol) in symbols.iter().enumerate() {
                // Unused local rows may refer to a previous larger palette, as in prepare.
                let colour = palette
                    .get(usize::from(symbol))
                    .copied()
                    .unwrap_or([0.0; 3]);
                let e = [v[0] - colour[0], v[1] - colour[1], v[2] - colour[2]];
                self.fixed[id][n] = (e[0] * e[0] + e[1] * e[1]) + e[2] * e[2];
            }
        }
    }

    #[inline]
    pub(super) fn fixed(&self, id: usize) -> Option<&[f32; 16]> {
        self.fixed.get(id)
    }

    #[inline]
    pub(super) fn fill(&self, id: usize, v: [f32; 3], out: &mut [f32; 16]) -> bool {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            match self.groups {
                0 => false,
                1 => self.fill_groups::<1>(id, v, out),
                2 => self.fill_groups::<2>(id, v, out),
                3 => self.fill_groups::<3>(id, v, out),
                4 => self.fill_groups::<4>(id, v, out),
                _ => unreachable!("at most sixteen shortlisted colours"),
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            let _ = (id, v, out);
            false
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    fn fill_groups<const GROUPS: usize>(
        &self,
        id: usize,
        v: [f32; 3],
        out: &mut [f32; 16],
    ) -> bool {
        let rows = &self.rows[id * GROUPS..][..GROUPS];
        // SAFETY: each row has three channels of four floats, out has sixteen entries,
        // and prepare bounds the number of groups to four on this NEON target.
        unsafe {
            use std::arch::aarch64::*;
            let l = vdupq_n_f32(v[0]);
            let a = vdupq_n_f32(v[1]);
            let b = vdupq_n_f32(v[2]);
            for (row, output) in rows.iter().zip(out.chunks_exact_mut(4)) {
                let x = vsubq_f32(l, vld1q_f32(row[0].as_ptr()));
                let y = vsubq_f32(a, vld1q_f32(row[1].as_ptr()));
                let z = vsubq_f32(b, vld1q_f32(row[2].as_ptr()));
                let d = vaddq_f32(vaddq_f32(vmulq_f32(x, x), vmulq_f32(y, y)), vmulq_f32(z, z));
                vst1q_f32(output.as_mut_ptr(), d);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_distances_preserve_every_scalar_bit_and_unused_lanes() {
        let mut seed = 738994361u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        let mut palette: Vec<[f32; 3]> = (0..255)
            .map(|_| std::array::from_fn(|_| next() as f32 * (130.0 / u32::MAX as f32) - 30.0))
            .collect();
        palette[1] = palette[0];
        for k in [4, 7, 8, 15, 16] {
            let symbols: Vec<u8> = (0..MAX_IDS * k).map(|_| (next() % 255) as u8).collect();
            let mut cache = Distances::default();
            cache.prepare(&symbols, &palette, k, true);
            for id in 0..MAX_IDS {
                for _ in 0..32 {
                    let v =
                        std::array::from_fn(|_| next() as f32 * (160.0 / u32::MAX as f32) - 45.0);
                    let mut actual = [f32::NEG_INFINITY; 16];
                    let packed = cache.fill(id, v, &mut actual);
                    assert_eq!(
                        packed,
                        cfg!(all(target_arch = "aarch64", target_feature = "neon"))
                    );
                    if !packed {
                        continue;
                    }
                    for n in 0..k {
                        let p = palette[usize::from(symbols[id * k + n])];
                        let e: [f32; 3] = std::array::from_fn(|c| v[c] - p[c]);
                        let expected = (e[0] * e[0] + e[1] * e[1]) + e[2] * e[2];
                        assert_eq!(
                            actual[n].to_bits(),
                            expected.to_bits(),
                            "k={k} id={id} n={n}"
                        );
                    }
                    assert!(actual[k.div_ceil(4) * 4..]
                        .iter()
                        .all(|&d| d == f32::NEG_INFINITY));
                }
            }
            cache.prepare(&symbols, &palette, k, false);
            assert!(!cache.fill(0, [0.0; 3], &mut [0.0; 16]));
        }
    }

    #[test]
    fn packed_allocation_stays_bounded_when_the_source_book_changes() {
        let mut cache = Distances::default();
        for ids in [65, 199, 301, 401, MAX_IDS] {
            for k in [4, 7, 8, 15, 16] {
                cache.prepare(&vec![0; ids * k], &[[0.0; 3]], k, true);
                assert!(cache.rows.capacity() * std::mem::size_of::<Block>() <= PACKED_BYTES);
            }
        }
    }

    #[test]
    fn large_books_and_short_lists_do_not_allocate_a_distance_cache() {
        let mut cache = Distances::default();
        for (k, ids) in [(3, 10), (8, MAX_IDS + 1)] {
            cache.prepare(&vec![0; ids * k], &[[0.0; 3]], k, true);
            assert!(cache.rows.is_empty());
            assert!(!cache.fill(0, [0.0; 3], &mut [0.0; 16]));
        }
    }

    #[test]
    fn fixed_costs_keep_scalar_bits_and_do_not_leak_between_modes() {
        let palette: Vec<[f32; 3]> = (0..16)
            .map(|n| [n as f32 * 0.125, n as f32 - 7.0, n as f32 * -0.5])
            .collect();
        let lab = [
            [-0.0, 0.0, -0.0],
            palette[0],
            palette[1],
            [f32::from_bits(1), 0.0, 0.0],
            [f32::MAX, 0.0, 0.0],
            [30.0, -0.5, 4.0],
        ];
        let mut cache = Distances::default();
        for k in [4, 7, 8, 15, 16] {
            let symbols: Vec<u8> = (0..lab.len() * k).map(|n| (n % 16) as u8).collect();
            cache.prepare_fixed(&symbols, &palette, &lab, k, true);
            let mut packed = Distances::default();
            packed.prepare(&symbols, &palette, k, true);
            assert!(!cache.fill(0, lab[0], &mut [0.0; 16]));
            for (id, v) in lab.iter().enumerate() {
                let canonical = v.map(|value| value + 0.0);
                let fixed = cache.fixed(id).unwrap();
                for n in 0..k {
                    let colour = palette[usize::from(symbols[id * k + n])];
                    let error = std::array::from_fn::<_, 3, _>(|c| canonical[c] - colour[c]);
                    let expected =
                        (error[0] * error[0] + error[1] * error[1]) + error[2] * error[2];
                    assert_eq!(fixed[n].to_bits(), expected.to_bits());
                }
                assert!(fixed[k..].iter().all(|&cost| cost == 0.0));
                let mut actual = [0.0; 16];
                if packed.fill(id, canonical, &mut actual) {
                    assert_eq!(
                        fixed[..k].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        actual[..k].iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }
            }
            cache.prepare(&symbols, &palette, k, true);
            assert!(cache.fixed(0).is_none());
            cache.prepare_fixed(&symbols, &palette, &lab, k, false);
            assert!(cache.fixed(0).is_none());
            assert!(!cache.fill(0, lab[0], &mut [0.0; 16]));
        }
    }

    #[test]
    fn fixed_and_packed_capacities_stay_within_their_separate_bounds() {
        let mut cache = Distances::default();
        for ids in [65, 199, 301, 401, MAX_IDS] {
            for k in [4, 7, 8, 15, 16] {
                let symbols = vec![0; ids * k];
                cache.prepare(&symbols, &[[0.0; 3]], k, true);
                cache.prepare_fixed(&symbols, &[[0.0; 3]], &vec![[0.0; 3]; ids], k, true);
                assert!(cache.rows.capacity() * std::mem::size_of::<Block>() <= PACKED_BYTES);
                assert!(cache.fixed.capacity() * std::mem::size_of::<[f32; 16]>() <= FIXED_BYTES);
                assert!(cache.fixed(ids - 1).is_some());
            }
        }
        cache.prepare_fixed(
            &vec![0; (MAX_IDS + 1) * 8],
            &[[0.0; 3]],
            &vec![[0.0; 3]; MAX_IDS + 1],
            8,
            true,
        );
        assert!(cache.fixed(0).is_none());
        cache.prepare_fixed(&[0; 3], &[[0.0; 3]], &[[0.0; 3]], 3, true);
        assert!(cache.fixed(0).is_none());
    }

    #[test]
    fn fixed_rows_refresh_when_books_shrink_and_grow_across_boundaries() {
        let mut cache = Distances::default();
        for k in [4, 7, 16] {
            for (phase, len) in [MAX_IDS, 66, MAX_IDS].into_iter().enumerate() {
                let shortlist: Vec<u8> = (0..len * k).map(|n| (n % 16) as u8).collect();
                let lab: Vec<[f32; 3]> = (0..len)
                    .map(|id| [id as f32 * 0.125, phase as f32, -0.0])
                    .collect();
                let palette: Vec<[f32; 3]> = (0..16)
                    .map(|id| [id as f32, phase as f32 * 2.0, 0.0])
                    .collect();
                cache.prepare_fixed(&shortlist, &palette, &lab, k, true);
                for id in [0, 1, 63, 64, 65, 127, 255, 256, 511]
                    .into_iter()
                    .filter(|&id| id < len)
                {
                    let source = lab[id].map(|v| v + 0.0);
                    for slot in 0..k {
                        let colour = palette[usize::from(shortlist[id * k + slot])];
                        let error: [f32; 3] = std::array::from_fn(|c| source[c] - colour[c]);
                        let expected =
                            (error[0] * error[0] + error[1] * error[1]) + error[2] * error[2];
                        assert_eq!(cache.fixed(id).unwrap()[slot].to_bits(), expected.to_bits());
                    }
                }
                assert!(cache.fixed(len).is_none());
                assert!(cache.fixed.capacity() * std::mem::size_of::<[f32; 16]>() <= FIXED_BYTES);
            }
        }
    }

    #[test]
    fn unused_local_rows_can_retain_symbols_from_a_larger_palette() {
        let mut cache = Distances::default();
        let symbols = [0, 0, 0, 0, 251, 197, 81, 30];
        cache.prepare(&symbols, &[[1.0, 2.0, 3.0]], 4, true);
        let mut d = [0.0; 16];
        if cache.fill(0, [3.0, 1.0, 4.0], &mut d) {
            assert_eq!(d[..4], [6.0; 4]);
        }
    }
}
