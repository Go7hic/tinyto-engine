use super::*;

#[derive(Clone, Copy)]
pub(super) struct SplitSettings {
    pub(super) min: usize,
    pub(super) threshold: i64,
    pub(super) short: bool,
    pub(super) depth: u8,
    pub(super) split_luma4: bool,
    pub(super) min_recursive_rate: i64,
}

impl SplitSettings {
    pub(super) fn inter_depth(self) -> u8 { if self.min > 0 { self.depth } else { 0 } }
}

pub(super) fn split_settings() -> SplitSettings {
    crate::scoped_once!(SplitSettings, || SplitSettings {
        min: crate::preset::tuning_var("R108_SPLIT").ok().and_then(|s| s.parse().ok()).unwrap_or(0),
        short: crate::preset::tuning_var("R108_TU8").as_deref() == Ok("1"),
        threshold: crate::preset::tuning_var("R108_SPLIT_THRESHOLD").ok().and_then(|s| s.parse().ok()).unwrap_or(36),
        depth: crate::preset::tuning_var("R119_P_RQT_DEPTH").ok().and_then(|s|s.parse::<u8>().ok()).unwrap_or(1).clamp(1, 3),
        split_luma4: crate::preset::tuning_var("R119_P_RQT4").as_deref() == Ok("1"),
        min_recursive_rate: crate::preset::tuning_var("R119_P_RQT_MIN_RATE").ok().and_then(|s|s.parse::<i64>().ok())
            .unwrap_or(20).clamp(0, 100_000),
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ResidualTrial {
    pub(super) ac: i64,
    pub(super) intra_ac: i64,
    pub(super) chroma_ac: i64,
    pub(super) group: i64,
    pub(super) rate: i64,
    pub(super) guard: i64,
    pub(super) staged: bool,
    pub(super) min_size: usize,
    pub(super) anchor:bool,
    pub(super) span:usize,
    pub(super) max_size:usize,
    pub(super) targeted:bool,
    pub(super) zero_plane: u8,
}

pub(super) fn residual_trial(anchor:bool) -> ResidualTrial {
    (&crate::scoped_once!([ResidualTrial;2], || {
        let value = |key| crate::preset::tuning_var(key).ok().and_then(|s| s.parse().ok()).unwrap_or_default();
        let base=ResidualTrial {
            ac: value("R108_AC"), intra_ac: value("R108_INTRA"), chroma_ac: value("R108_CHROMA"),
            group: value("R108_COEF_GROUP"), rate: value("R108_RATE"), guard: value("R108_GUARD"),
            staged:false,min_size:0,anchor:false,span:8,max_size:32,targeted:false,zero_plane:0,
        };
        let get = |key:&str, default:i64| crate::preset::tuning_var(key).ok().and_then(|s|s.parse().ok()).unwrap_or(default);
        let anchor = ResidualTrial {
            ac:get("R109_ANCHOR_AC",base.ac),
            intra_ac:get("R109_ANCHOR_INTRA",base.intra_ac),
            group:get("R109_ANCHOR_GROUP",base.group),
            guard:get("R109_ANCHOR_GUARD",base.guard),
            staged:get("R109_ANCHOR_STAGED",0)>0,
            min_size:get("R109_ANCHOR_MIN",0).max(0) as usize,
            anchor:true,
            span:match get("R109_ANCHOR_SPAN",8) {4=>4,16=>16,_=>8},
            max_size:get("R109_ANCHOR_MAX",32).clamp(4,32) as usize,
            targeted:get("R109_ANCHOR_TARGETED",0)>0,
            zero_plane:u8::from(p_zero_limits()[..2].iter().any(|&limit| limit != 0)),
            ..base
        };
        [base,anchor]
    }))[usize::from(anchor)]
}

#[derive(Clone, Copy)]
pub(super) struct TileRefStats {
    pub(super) mu0: f64,
    pub(super) mu0_sq: f64,
    pub(super) var0: f64,
    pub(super) ssim1: f64,
}

pub(super) struct TextureRefCache<'a, const N: usize> {
    pub(super) source: &'a [[i32; N]; N],
    pub(super) original: &'a [[i32; N]; N],
    pub(super) side: usize,
    pub(super) n: f64,
    pub(super) c1: f64,
    pub(super) c2: f64,
    pub(super) populated: usize,
    pub(super) tiles: [std::mem::MaybeUninit<TileRefStats>; 64],
}

impl<'a, const N: usize> TextureRefCache<'a, N> {
    #[inline]
    pub(super) fn new(source: &'a [[i32; N]; N], original: &'a [[i32; N]; N], span: usize) -> Self {
        let side = N.min(span);
        let n = (side * side) as f64;
        Self {
            source,
            original,
            side,
            n,
            c1: 6.5025 * n.powi(2),
            c2: 58.5225 * n.powi(2),
            populated: 0,
            tiles: [std::mem::MaybeUninit::uninit(); 64],
        }
    }

    pub(super) fn permits(&mut self, trial: &[[i32; N]; N], guard: i64) -> bool {
        let threshold = guard as f64 / 5000.0;
        let side = self.side;
        let n = self.n;
        let c1 = self.c1;
        let c2 = self.c2;
        let mut sum = 0.0;
        let mut tile_idx = 0usize;
        for by in (0..N).step_by(side) {
            for bx in (0..N).step_by(side) {
                debug_assert!(tile_idx < 64);
                let tile = if tile_idx < self.populated {
                    // SAFETY: all indices `< self.populated` were initialized in prior iterations.
                    unsafe { self.tiles[tile_idx].assume_init() }
                } else {
                    let [s0, s1, v0, v1, c01] = texture_stats_ref(self.source, self.original, [bx, by], side);
                    let mu0 = f64::from(s0);
                    let mu1 = f64::from(s1);
                    let mu0_sq = mu0.powi(2);
                    let var0 = n * f64::from(v0) - mu0_sq;
                    let var1 = n * f64::from(v1) - mu1.powi(2);
                    let covar1 = n * f64::from(c01) - mu0 * mu1;
                    let ssim1 = ((2.0 * mu0 * mu1 + c1) / (mu0_sq + mu1.powi(2) + c1))
                        * ((2.0 * covar1 + c2) / (var0 + var1 + c2));
                    let entry = TileRefStats { mu0, mu0_sq, var0, ssim1 };
                    self.tiles[tile_idx].write(entry);
                    self.populated = tile_idx + 1;
                    entry
                };
                let [s2, v2, c02] = texture_stats_trial(self.source, trial, [bx, by], side);
                let mu2 = f64::from(s2);
                let var2 = n * f64::from(v2) - mu2.powi(2);
                let covar2 = n * f64::from(c02) - tile.mu0 * mu2;
                let ssim2 = ((2.0 * tile.mu0 * mu2 + c1) / (tile.mu0_sq + mu2.powi(2) + c1))
                    * ((2.0 * covar2 + c2) / (tile.var0 + var2 + c2));
                let loss = tile.ssim1 - ssim2;
                if loss > 3.0 * threshold {
                    return false;
                }
                sum += loss;
                tile_idx += 1;
            }
        }
        sum <= threshold * (N * N) as f64 / n
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn texture_permits<const N: usize>(
    source: &[[i32; N]; N],
    original: &[[i32; N]; N],
    trial: &[[i32; N]; N],
    guard: i64,
    span: usize,
) -> bool {
    let threshold = guard as f64 / 5000.0;
    let side = N.min(span);
    let n = (side * side) as f64;
    let c1 = 6.5025 * n.powi(2);
    let c2 = 58.5225 * n.powi(2);
    let mut sum = 0.0;
    for by in (0..N).step_by(side) {
        for bx in (0..N).step_by(side) {
            let [s0, s1, s2, v0, v1, v2, c01, c02] = texture_stats([source, original, trial], [bx, by], side);
            let (sums, squares, cross) = ([s0, s1, s2], [v0, v1, v2], [c01, c02]);
            let mu = sums.map(f64::from);
            let variance = std::array::from_fn::<_,3,_>(|i| n * f64::from(squares[i])-mu[i].powi(2));
            let ssim = |i: usize| {
                let covar = n * f64::from(cross[i-1])-mu[0]*mu[i];
                ((2.0 * mu[0] * mu[i] + c1) / (mu[0].powi(2)+mu[i].powi(2)+c1))
                    * ((2.0*covar+c2)/(variance[0]+variance[i]+c2))
            };
            let loss=ssim(1)-ssim(2);
            if loss > 3.0 * threshold { return false; }
            sum += loss;
        }
    }
    sum <= threshold * (N*N) as f64/n
}

#[cfg(test)]
#[test]
fn cached_texture_permits_matches_uncached() {
    let source: [[i32; 32]; 32] = std::array::from_fn(|y| {
        std::array::from_fn(|x| (y as i32 * 37 + x as i32 * 53 + (x ^ y) as i32 * 11) & 255)
    });
    let original: [[i32; 32]; 32] = std::array::from_fn(|y| {
        std::array::from_fn(|x| (source[y][x] + ((x * 7 + y * 3) as i32 % 9) - 4).clamp(0, 255))
    });
    for span in [4, 8, 16] {
        let mut cache = TextureRefCache::new(&source, &original, span);
        for k in 0..12 {
            let trial: [[i32; 32]; 32] = std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    (original[y][x] + ((x * (k + 3) + y * (k + 5)) as i32 % (2 * k as i32 + 5)) - (k as i32 + 2))
                        .clamp(0, 255)
                })
            });
            for guard in [5, 12, 25, 50, 120] {
                assert_eq!(
                    cache.permits(&trial, guard),
                    texture_permits(&source, &original, &trial, guard, span),
                );
            }
        }
    }
}

pub(super) fn residual_bits<const N: usize>(matrix: &[[i32; N]; N], baseline: i64, model: i64) -> i64 {
    let mut last = [0; 2];
    let mut groups = 0u64;
    let mut zeros = 0;
    for (y, row) in matrix.iter().enumerate() {
        for (x, &level) in row.iter().enumerate() {
            if level != 0 {
                if x / 4 + y / 4 > last[0] / 4 + last[1] / 4
                    || x / 4 + y / 4 == last[0] / 4 + last[1] / 4 && x + y > last[0] + last[1]
                {
                    last = [x, y];
                }
                groups |= 1u64 << (x / 4 + (N / 4) * (y / 4));
            } else {
                zeros += 1;
            }
        }
    }
    let [x, y] = last;
    let coordinate = |v: usize| (v as i64).min(3) + i64::from(v.max(1).ilog2().saturating_sub(1)) * 2;
    let overhead = coordinate(x) + coordinate(y) + (x / 4 + y / 4) as i64 / 2;
    let group_significance = i64::from(groups.count_ones().saturating_sub(1));
    let count = N * N - zeros;
    let signal_discount = (count as i64 * model) / 16;
    (baseline + (overhead + group_significance) * model / 4 - signal_discount).max(1)
}

pub(super) fn color_intra_options() -> u8 {
    crate::scoped_once!(u8, ||crate::preset::tuning_var("R108_COLOR_INTRA").ok().and_then(|s|s.parse().ok()).unwrap_or(0))
}


pub(super) fn bm_features()->u8 {
    crate::scoped_once!(u8, || u8::from(crate::preset::tuning_var_os("R108_BMOTION").is_some())
                    | u8::from(crate::preset::tuning_var_os("R108_BUNI").is_some())<<1)
}


pub(super) fn compound_sweep_limit() -> u32 {
    crate::scoped_once!(u32, || match crate::preset::tuning_var("R407_B_COMPOUND_SWEEP_LIMIT").as_deref() {
        Ok("off") => u32::MAX,
        Ok(value) => value.parse::<u32>().ok().unwrap_or(0).min(32),
        Err(_) => 0,
    })
}

pub(super) fn rdoq_roles() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R490_RDOQ_ROLES")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(15)
        & 15)
}

pub(super) fn min_cu16_roles() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R490_MIN_CU16_ROLES")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(0)
        & 15)
}

#[derive(Clone, Copy)]
pub(super) struct RskipPolicy {
    pub(super) edge_threshold: u32,
    pub(super) cbf_divisor: u8,
    pub(super) roles: u8,
}

pub(super) fn rskip_policy(role: u8) -> Option<RskipPolicy> {
    let policy = crate::scoped_once!(Option<RskipPolicy>, || {
        let raw = crate::preset::tuning_var("R491_RSKIP").ok()?;
        let mut fields = raw.split(',');
        let edge_threshold = fields.next()?.parse::<u32>().ok()?;
        let cbf_divisor = fields.next().and_then(|v| v.parse::<u8>().ok()).unwrap_or(1);
        let roles = fields.next().and_then(|v| v.parse::<u8>().ok()).unwrap_or(14) & 14;
        (roles != 0 && (edge_threshold != 0 || cbf_divisor != 0)).then_some(RskipPolicy {
            edge_threshold,
            cbf_divisor,
            roles,
        })
    })?;
    (policy.roles & role != 0).then_some(policy)
}

#[derive(Clone, Copy)]
pub(super) struct HexMePolicy {
    pub(super) mode: u8,
    pub(super) early_thresh: u32,
    pub(super) compound_thresh: u32,
}

pub(super) fn hex_me_policy() -> Option<HexMePolicy> {
    crate::scoped_once!(Option<HexMePolicy>, || {
        let raw = crate::preset::tuning_var("R492_HEX_ME").ok()?;
        let mut fields = raw.split(',');
        let mode = fields.next()?.parse::<u8>().ok()?;
        if mode == 0 {
            return None;
        }
        let early_thresh = fields.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(12);
        let compound_thresh = match fields.next() {
            Some("off") => u32::MAX,
            Some(v) => v.parse::<u32>().ok().unwrap_or(16),
            None => 16,
        };
        Some(HexMePolicy { mode, early_thresh, compound_thresh })
    })
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct WppPolicy {
    pub workers: usize,
    pub roles: u8,
}

pub(in crate::heic) fn wpp_policy() -> Option<WppPolicy> {
    crate::scoped_once!(Option<WppPolicy>, || {
        let raw = crate::preset::tuning_var("R494_WPP").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "0" || trimmed.eq_ignore_ascii_case("off") {
            return None;
        }
        if trimmed.eq_ignore_ascii_case("serial") {
            return Some(WppPolicy { workers: 1, roles: 15 });
        }
        let mut fields = trimmed.split(',');
        let workers = match fields.next() {
            Some("auto") | Some("on") | Some("1") | None => crate::preset::tuning_var("R147_WORKERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
                .clamp(1, 8),
            Some(v) => v.parse::<usize>().ok()?.clamp(1, 8),
        };
        let roles = fields
            .next()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(15)
            & 15;
        Some(WppPolicy { workers, roles })
    })
}

pub(in crate::heic) fn wpp_enabled() -> bool {
    wpp_policy().is_some()
}

pub(super) fn compute_still_variance_aq<T: Copy + Into<i32>>(
    planes: &[Plane<'_, T>; 3],
    [padded_w, padded_h]: [usize; 2],
    depth: u8,
    strength_tenths: i16,
    max_range: i8,
) -> (usize, Vec<i8>) {
    let cols = padded_w.div_ceil(16);
    let rows = padded_h.div_ceil(16);
    let shift = 2 * i32::from(depth - 8);
    let mut energies = Vec::with_capacity(cols * rows);
    let mut sum_energy = 0.0f64;

    let sub_var_8x8 = |plane: &Plane<'_, T>, bx: usize, by: usize| -> f64 {
        let mut s = 0i64;
        let mut sq = 0i64;
        for dy in 0..8 {
            for dx in 0..8 {
                let v = i64::from(plane.original(bx + dx, by + dy));
                s += v;
                sq += v * v;
            }
        }
        let var = ((64 * sq - s * s).max(0) >> shift) as f64 / (64.0 * 64.0);
        var
    };
    let sub_var_4x4 = |plane: &Plane<'_, T>, bx: usize, by: usize| -> f64 {
        let mut s = 0i64;
        let mut sq = 0i64;
        for dy in 0..4 {
            for dx in 0..4 {
                let v = i64::from(plane.original(bx + dx, by + dy));
                s += v;
                sq += v * v;
            }
        }
        let var = ((16 * sq - s * s).max(0) >> shift) as f64 / (16.0 * 16.0);
        var
    };

    for by in 0..rows {
        for bx in 0..cols {
            let x0 = bx * 16;
            let y0 = by * 16;
            // Average 8x8 luma sub-block variance (spatial variance AQ) + chroma variance.
            let y_var = 0.25
                * (sub_var_8x8(&planes[0], x0, y0)
                    + sub_var_8x8(&planes[0], x0 + 8, y0)
                    + sub_var_8x8(&planes[0], x0, y0 + 8)
                    + sub_var_8x8(&planes[0], x0 + 8, y0 + 8));
            let cx0 = x0 / 2;
            let cy0 = y0 / 2;
            let cb_var = 0.25
                * (sub_var_4x4(&planes[1], cx0, cy0)
                    + sub_var_4x4(&planes[1], cx0 + 4, cy0)
                    + sub_var_4x4(&planes[1], cx0, cy0 + 4)
                    + sub_var_4x4(&planes[1], cx0 + 4, cy0 + 4));
            let cr_var = 0.25
                * (sub_var_4x4(&planes[2], cx0, cy0)
                    + sub_var_4x4(&planes[2], cx0 + 4, cy0)
                    + sub_var_4x4(&planes[2], cx0, cy0 + 4)
                    + sub_var_4x4(&planes[2], cx0 + 4, cy0 + 4));
            let ac_energy = (y_var + 0.25 * (cb_var + cr_var)).max(1.0);
            let log_e = ac_energy.log2();
            energies.push(log_e);
            sum_energy += log_e;
        }
    }
    let mean_e = if energies.is_empty() {
        0.0
    } else {
        sum_energy / energies.len() as f64
    };
    let strength = f64::from(strength_tenths) / 10.0;
    let limit = i32::from(max_range.max(0));
    let deltas = energies
        .into_iter()
        .map(|e| (strength * (e - mean_e)).round().clamp(-limit as f64, limit as f64) as i8)
        .collect();
    (cols, deltas)
}

pub(super) fn psy_rd_strength() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R493_PSY_RD")
        .ok()
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or(0)
        .clamp(0, 128))
}

#[inline]
pub(super) fn block_ac_energy_scalar<const N: usize>(block: &[[i32; N]; N]) -> i64 {
    let mut sum = 0i64;
    for row in block {
        for &v in row {
            sum += i64::from(v);
        }
    }
    let shift = (N * N).ilog2();
    let mean = (sum + (1i64 << (shift - 1))) >> shift;
    let mut energy = 0i64;
    for row in block {
        for &v in row {
            energy += (i64::from(v) - mean).abs();
        }
    }
    energy
}

#[inline]
pub(super) fn block_ac_energy<const N: usize>(block: &[[i32; N]; N]) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N >= 8 && N % 8 == 0 {
        // SAFETY: NEON is enabled on aarch64 and `block` is N*N contiguous i32 samples (N % 8 == 0).
        // Sample values are bounded (8/10-bit pixel domain), so signed 32-bit accumulators cannot overflow.
        unsafe {
            use std::arch::aarch64::*;
            let ptr = block.as_ptr().cast::<i32>();
            let len = N * N;
            let mut sum0 = vdupq_n_s32(0);
            let mut sum1 = vdupq_n_s32(0);
            let mut i = 0usize;
            while i < len {
                sum0 = vaddq_s32(sum0, vld1q_s32(ptr.add(i)));
                sum1 = vaddq_s32(sum1, vld1q_s32(ptr.add(i + 4)));
                i += 8;
            }
            let sum = i64::from(vaddvq_s32(vaddq_s32(sum0, sum1)));
            let shift = (N * N).ilog2();
            let mean = ((sum + (1i64 << (shift - 1))) >> shift) as i32;
            let vmean = vdupq_n_s32(mean);
            let mut e0 = vdupq_n_s32(0);
            let mut e1 = vdupq_n_s32(0);
            let mut i = 0usize;
            while i < len {
                e0 = vaddq_s32(e0, vabdq_s32(vld1q_s32(ptr.add(i)), vmean));
                e1 = vaddq_s32(e1, vabdq_s32(vld1q_s32(ptr.add(i + 4)), vmean));
                i += 8;
            }
            return i64::from(vaddvq_s32(vaddq_s32(e0, e1)));
        }
    }
    block_ac_energy_scalar(block)
}

pub(super) fn quiet_anchor_search() -> (usize,u8) {
    crate::scoped_once!((usize,u8), || {
        crate::preset::tuning_var("R134_P_QUIET").ok().and_then(|raw| {
            let (side,depth) = raw.split_once(',')?;
            Some((side.parse::<usize>().ok()?.clamp(8,32),depth.parse::<u8>().ok()?.min(2)))
        }).unwrap_or((33,0))
    })
}

pub(super) fn p_motion_config() -> [i64;5] {
    crate::scoped_once!([i64;5], || {
        ["R108_PM_COUNT","R108_PM_BIAS","R108_PM_RADIUS","R108_PM_METRIC","R108_PM_GUARD"]
            .map(|k|crate::preset::tuning_var(k).ok().and_then(|s|s.parse().ok()).unwrap_or(0))
    })
}

pub(super) fn bsplit_options()->(usize,i64,i64,i64) {
    crate::scoped_once!((usize,i64,i64,i64), ||{
        let get=|key,default|crate::preset::tuning_var(key).ok().and_then(|s|s.parse().ok()).unwrap_or(default);
        (get("R109_BSPLIT",0).max(0) as usize,get("R109_BSPLIT_MIN",20),
         get("R109_BSPLIT_PENALTY",3),get("R109_BSPLIT_ERR",0))
    })
}

pub(super) fn bsearch_grid()->usize {
    crate::scoped_once!(usize, ||crate::preset::tuning_var("R109_BSEARCH_GRID").ok()
        .and_then(|s|s.parse::<usize>().ok()).unwrap_or(4).clamp(4,8))
}
pub(super) fn bsearch_options()->(i16,usize,i64,u32){
    crate::scoped_once!((i16,usize,i64,u32), ||{
        let get=|key,default|crate::preset::tuning_var(key).ok().and_then(|s|s.parse::<i64>().ok()).unwrap_or(default);
        (get("R109_BSEARCH",0).clamp(0,64) as i16,get("R109_BSEARCH_COUNT",2).clamp(1,3) as usize,
         get("R109_BSEARCH_COST",3).max(0),get("R109_BSEARCH_ERR",7).clamp(0,50) as u32)
    })
}

pub(super) fn bsearch_metric()->[i64;2] {
    crate::scoped_once!([i64;2], ||["R109_BSEARCH_METRIC","R109_BSEARCH_GUARD"].map(|key|
        crate::preset::tuning_var(key).ok().and_then(|s|s.parse::<i64>().ok()).unwrap_or(0).clamp(0,50)))
}

pub(in crate::heic) fn satd4_local(rows:[[i32;4];4])->u32 {
    let walsh=|[a,b,c,d]:[i32;4]| {
        [a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d]
    };
    let rows=rows.map(walsh);
    let score=(0..4).map(|j|walsh(rows.map(|r|r[j])).into_iter()
        .map(i32::unsigned_abs).sum::<u32>()).sum::<u32>();
    (score+1)/2
}

pub(super) fn wide_model()->bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var_os("R112_DENSE").is_some())
}

pub(super) fn b_extra()->bool {
    crate::scoped_once!(bool, ||crate::preset::tuning_var_os("R112_B_EXTRA").is_some())
}

#[derive(Clone, Copy, Default)]
pub(super) struct BRegionSeed(pub(super) [Vector;6]);

impl BRegionSeed {
    pub(super) fn at(self,x:usize,y:usize,width:usize,height:usize)->Vector {
        self.0[(y*2/height).min(1)*3+(x*3/width).min(2)]
    }
}

pub(super) fn b_region_seed<T: Copy+Into<i32>>(source:&[T],[width,height]:[usize;2],reference:&[u8],stride:usize)->BRegionSeed {
    pub(super) const M:usize=12;
    pub(super) const STEP:usize=24;
    if width < 6*M || height < 4*M {
        return BRegionSeed::default();
    }
    let smooth=|x:usize,y:usize| {
        (source[y*width+x].into()+source[y*width+x+1].into()
            +source[(y+1)*width+x].into()+source[(y+1)*width+x+1].into()+2)>>2
    };
    BRegionSeed(std::array::from_fn(|zone| {
        let region_x=zone%3;
        let region_y=zone/3;
        let left=(width*region_x/3).max(M);
        let right=(width*(region_x+1)/3).min(width-M);
        let top=(height*region_y/2).max(M);
        let bottom=(height*(region_y+1)/2).min(height-M);
        let mut points=Vec::new();
        for y in (top..bottom).step_by(STEP) {
            for x in (left..right).step_by(STEP) {
                points.push((x,y,smooth(x,y)));
            }
        }
        let score=|dx:i16,dy:i16,cutoff:u32| {
            let mut sad=0;
            for &(x,y,value) in &points {
                let x=x.wrapping_add_signed(dx as isize);
                let y=y.wrapping_add_signed(dy as isize);
                let i=y*stride+x;
                let actual=(i32::from(reference[i])+i32::from(reference[i+1])
                    +i32::from(reference[i+stride])+i32::from(reference[i+stride+1])+2)>>2;
                sad+=value.abs_diff(actual);
                if sad>=cutoff {return None;}
            }
            Some(sad)
        };
        let co=score(0,0,u32::MAX).unwrap();
        let mut best=(0i16,0i16,co);
        let test=|x,y,best:&mut (i16,i16,u32)| {
            if let Some(sad)=score(x,y,best.2) {
                *best=(x,y,sad);
            }
        };
        for y in [-8,-4,0,4,8] {
            for x in [-8,-4,0,4,8] {
                test(x,y,&mut best);
            }
        }
        for step in [2,1] {
            let (x,y,_)=best;
            for dy in [-step,0,step] {
                for dx in [-step,0,step] {
                    test((x+dx).clamp(-8,8),(y+dy).clamp(-8,8),&mut best);
                }
            }
        }
        let (x,y,score)=best;
        if score*8 < co*7 {Vector{x:4*x,y:4*y}} else {Vector::ZERO}
    }))
}

#[inline]
pub(super) fn b_sample_lists(references: [&Reference; 2], vectors: [Vector; 2], lists: u8, weight: i32) -> (u8, i32) {
    if cfg!(r270_in_place_b_blend) && lists == 3 && vectors[0] == vectors[1]
        && std::ptr::eq(references[0], references[1])
    {
        // The two weights sum to sixteen. Equal inputs use one sample
        // with weight eight and the matching single-list rounding.
        (1, 8)
    } else {
        (lists, weight)
    }
}

#[inline]
pub(super) fn predict_b_references<const N: usize>(
    filters: [Interpolation; 2], references: [&Reference; 2], component: usize, stride: usize, lists: u8, weight: i32,
) -> [[i32; N]; N] {
    let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_b_references_into(filters, references, component, stride, lists, weight, &mut out);
    // SAFETY: predict_b_references_into initialized all N*N elements of out.
    unsafe { out.assume_init() }
}

#[inline]
pub(super) fn predict_b_references_into<const N: usize>(
    filters: [Interpolation; 2], references: [&Reference; 2], component: usize, stride: usize, lists: u8, weight: i32,
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    let planes = references.map(|r| r.planes[component].as_slice());
    #[cfg(r326_luma_cache)]
    if component == 0 {
        let cached: [_; 2] = std::array::from_fn(|i| {
            if lists & (1 << i) == 0 { return None; }
            references[i].horizontal_luma.as_ref()?.get(filters[i], planes[i], stride, false)
        });
        if cached.iter().any(Option::is_some) {
            predict_b_samples_write(|i, dst| {
                if let Some(horizontal) = cached[i] {
                    dst.write(filters[i].predict_cached_luma(horizontal, stride));
                } else {
                    filters[i].predict_internal_into(planes[i], stride, dst);
                }
            }, lists, weight, out);
            return;
        }
    }
    predict_b_block_into(filters, planes, stride, lists, weight, out);
}

#[inline]
pub(super) fn predict_b_block<const N: usize>(
    filters: [Interpolation; 2], planes: [&[u8]; 2], stride: usize, lists: u8, weight: i32,
) -> [[i32; N]; N] {
    let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_b_block_into(filters, planes, stride, lists, weight, &mut out);
    // SAFETY: predict_b_block_into initialized all N*N elements of out.
    unsafe { out.assume_init() }
}

#[inline]
pub(super) fn predict_b_block_into<const N: usize>(
    filters: [Interpolation; 2], planes: [&[u8]; 2], stride: usize, lists: u8, weight: i32,
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    #[cfg(r320_integer_prediction)]
    {
        let origin = |i: usize| filters[i].integer_origin().map(|[x, y]| y * stride + x);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if N >= 8 && N.is_multiple_of(8) {
            use std::arch::aarch64::*;
            match lists {
                1 | 2 => {
                    let list = usize::from(lists == 2);
                    if let Some(start) = origin(list) {
                        let gain = if list == 0 { weight } else { 16 - weight };
                        assert!(start + (N - 1) * stride + N <= planes[list].len());
                        let dst = out.as_mut_ptr().cast::<[i32; N]>();
                        let src_base = planes[list].as_ptr();
                        unsafe {
                            let zero = vdupq_n_s32(0);
                            let max255 = vdupq_n_s32(255);
                            let round = vdupq_n_s32(4);
                            for y in 0..N {
                                let srow = src_base.add(start + y * stride);
                                let drow = (*dst.add(y)).as_mut_ptr();
                                for x in (0..N).step_by(8) {
                                    let w16 = vmovl_u8(vld1_u8(srow.add(x)));
                                    let mut lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16)));
                                    let mut hi = vreinterpretq_s32_u32(vmovl_high_u16(w16));
                                    if gain != 8 {
                                        lo = vminq_s32(vmaxq_s32(vshrq_n_s32::<3>(vaddq_s32(vmulq_n_s32(lo, gain), round)), zero), max255);
                                        hi = vminq_s32(vmaxq_s32(vshrq_n_s32::<3>(vaddq_s32(vmulq_n_s32(hi, gain), round)), zero), max255);
                                    }
                                    vst1q_s32(drow.add(x), lo);
                                    vst1q_s32(drow.add(x + 4), hi);
                                }
                            }
                            return;
                        }
                    }
                }
                _ if let (Some(left), Some(right)) = (origin(0), origin(1)) => {
                    assert!(left + (N - 1) * stride + N <= planes[0].len());
                    assert!(right + (N - 1) * stride + N <= planes[1].len());
                    let other_gain = 16 - weight;
                    let dst = out.as_mut_ptr().cast::<[i32; N]>();
                    let p0 = planes[0].as_ptr();
                    let p1 = planes[1].as_ptr();
                    unsafe {
                        let zero = vdupq_n_s32(0);
                        let max255 = vdupq_n_s32(255);
                        let round = vdupq_n_s32(8);
                        for y in 0..N {
                            let r0 = p0.add(left + y * stride);
                            let r1 = p1.add(right + y * stride);
                            let drow = (*dst.add(y)).as_mut_ptr();
                            for x in (0..N).step_by(8) {
                                let a16 = vmovl_u8(vld1_u8(r0.add(x)));
                                let b16 = vmovl_u8(vld1_u8(r1.add(x)));
                                if weight == 8 {
                                    let avg = vrhaddq_u16(a16, b16);
                                    vst1q_s32(drow.add(x), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(avg))));
                                    vst1q_s32(drow.add(x + 4), vreinterpretq_s32_u32(vmovl_high_u16(avg)));
                                } else {
                                    let alo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(a16)));
                                    let ahi = vreinterpretq_s32_u32(vmovl_high_u16(a16));
                                    let blo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16)));
                                    let bhi = vreinterpretq_s32_u32(vmovl_high_u16(b16));
                                    let lo = vminq_s32(vmaxq_s32(vshrq_n_s32::<4>(vaddq_s32(vmlaq_n_s32(vmulq_n_s32(alo, weight), blo, other_gain), round)), zero), max255);
                                    let hi = vminq_s32(vmaxq_s32(vshrq_n_s32::<4>(vaddq_s32(vmlaq_n_s32(vmulq_n_s32(ahi, weight), bhi, other_gain), round)), zero), max255);
                                    vst1q_s32(drow.add(x), lo);
                                    vst1q_s32(drow.add(x + 4), hi);
                                }
                            }
                        }
                        return;
                    }
                }
                _ => {}
            }
        }
        let row = |i: usize, start: usize, y: usize| -> &[u8; N] {
            let at = start + y * stride;
            planes[i][at..at + N].try_into().unwrap()
        };
        match lists {
            1 | 2 => {
                let list = usize::from(lists == 2);
                if let Some(start) = origin(list) {
                    let gain = if list == 0 { weight } else { 16 - weight };
                    if gain == 8 {
                        out.write(std::array::from_fn(|y| row(list, start, y).map(i32::from)));
                    } else {
                        out.write(std::array::from_fn(|y| row(list, start, y).map(|sample| {
                            ((gain * i32::from(sample) + 4) >> 3).clamp(0, 255)
                        })));
                    }
                    return;
                }
            }
            _ if let (Some(left), Some(right)) = (origin(0), origin(1)) => {
                // Both identity filters produce sample × 64. Fold that
                // factor into the final shift so each reference is read once.
                let other_gain = 16 - weight;
                out.write(std::array::from_fn(|y| {
                    let a = row(0, left, y);
                    let b = row(1, right, y);
                    std::array::from_fn(|x| {
                        ((weight * i32::from(a[x]) + other_gain * i32::from(b[x]) + 8) >> 4).clamp(0, 255)
                    })
                }));
                return;
            }
            _ => {}
        }
    }
    predict_b_samples_write(
        |i, dst| filters[i].predict_internal_into(planes[i], stride, dst),
        lists,
        weight,
        out,
    );
}

#[cfg(all(test, r320_integer_prediction))]
#[test]
fn direct_b_prediction_matches_the_interpolation_path() {
    pub(super) const DIMENSIONS: [usize; 2] = [48, 48];
    let stride = DIMENSIONS[0];
    let left: Vec<_> = (0..DIMENSIONS.iter().product::<usize>()).map(|n| (n * 29) as u8).collect();
    let right: Vec<_> = (0..left.len()).map(|n| (n * 91 + 38) as u8).collect();
    pub(super) fn check<const N: usize>(planes: [&[u8]; 2], stride: usize) {
        for chroma in [false, true] {
            for vector in [Vector::ZERO, Vector { x: 8, y: -8 }, Vector { x: 1, y: -3 }] {
                let filters = [vector, Vector { x: -8, y: 8 }]
                    .map(|v| Interpolation::new([5, 5], N, DIMENSIONS, v, chroma).unwrap());
                for lists in 1..=3 {
                    for weight in 0..=16 {
                        let ordinary = predict_b_samples(
                            |i| filters[i].predict_internal(planes[i], stride), lists, weight,
                        );
                        assert_eq!(predict_b_block::<N>(filters, planes, stride, lists, weight), ordinary);
                    }
                }
            }
        }
    }
    check::<4>([&left, &right], stride);
    check::<8>([&left, &right], stride);
    check::<16>([&left, &right], stride);
    check::<32>([&left, &right], stride);
}

pub(super) fn predict_b_samples<const N: usize>(
    interpolate: impl Fn(usize) -> [[i32; N]; N],
    lists: u8,
    weight: i32,
) -> [[i32; N]; N] {
    predict_b_samples_into(|i, dst| { dst.write(interpolate(i)); }, lists, weight)
}

#[inline]
pub(super) fn predict_b_samples_into<const N: usize>(
    interpolate: impl Fn(usize, &mut std::mem::MaybeUninit<[[i32; N]; N]>),
    lists: u8,
    weight: i32,
) -> [[i32; N]; N] {
    let mut out = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    predict_b_samples_write(interpolate, lists, weight, &mut out);
    // SAFETY: predict_b_samples_write initialized all N*N elements of out.
    unsafe { out.assume_init() }
}

#[inline]
pub(super) fn predict_b_samples_write<const N: usize>(
    interpolate: impl Fn(usize, &mut std::mem::MaybeUninit<[[i32; N]; N]>),
    lists: u8,
    weight: i32,
    out_buf: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        match lists {
            1 => interpolate(0, out_buf),
            2 => interpolate(1, out_buf),
            _ => interpolate(0, out_buf),
        }
        let ptr = out_buf.as_mut_ptr().cast::<i32>();
        let len = N * N;
        // SAFETY: interpolate initialized all N*N elements of out_buf in place.
        unsafe {
            let zero = vdupq_n_s32(0);
            let max255 = vdupq_n_s32(255);
            match lists {
                1 | 2 => {
                    let gain = if lists == 1 { weight } else { 16 - weight };
                    if gain == 8 {
                        let round = vdupq_n_s32(32);
                        for i in (0..len).step_by(4) {
                            let v = vld1q_s32(ptr.add(i));
                            let s = vshrq_n_s32::<6>(vaddq_s32(v, round));
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    } else {
                        let round = vdupq_n_s32(256);
                        for i in (0..len).step_by(4) {
                            let v = vld1q_s32(ptr.add(i));
                            let s = vshrq_n_s32::<9>(vaddq_s32(vmulq_n_s32(v, gain), round));
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    }
                }
                _ => {
                    let mut future_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
                    interpolate(1, &mut future_buf);
                    let fptr = future_buf.as_ptr().cast::<i32>();
                    if weight == 8 {
                        let round = vdupq_n_s32(64);
                        for i in (0..len).step_by(4) {
                            let a = vld1q_s32(ptr.add(i));
                            let b = vld1q_s32(fptr.add(i));
                            let s = vshrq_n_s32::<7>(vaddq_s32(vaddq_s32(a, b), round));
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    } else {
                        let w0 = weight;
                        let w1 = 16 - weight;
                        let round = vdupq_n_s32(512);
                        for i in (0..len).step_by(4) {
                            let a = vld1q_s32(ptr.add(i));
                            let b = vld1q_s32(fptr.add(i));
                            let sum = vaddq_s32(vmlaq_n_s32(vmulq_n_s32(a, w0), b, w1), round);
                            let s = vshrq_n_s32::<10>(sum);
                            vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s, zero), max255));
                        }
                    }
                }
            }
        }
        return;
    }
    let fetch = |i| {
        let mut buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        interpolate(i, &mut buf);
        unsafe { buf.assume_init() }
    };
    if cfg!(r270_in_place_b_blend) && lists == 3 && weight == 8 {
        let mut past = fetch(0);
        let future = fetch(1);
        for (left, &right) in past.iter_mut().flatten().zip(future.iter().flatten()) {
            *left = ((*left + right + 64) >> 7).clamp(0, 255);
        }
        out_buf.write(past);
        return;
    }
    out_buf.write(match lists {
        1 => fetch(0).map(|row| row.map(|sample| ((weight * sample + 256) >> 9).clamp(0, 255))),
        2 => fetch(1).map(|row| {
            row.map(|sample| (((16 - weight) * sample + 256) >> 9).clamp(0, 255))
        }),
        _ => {
            let past = fetch(0);
            let future = fetch(1);
            std::array::from_fn(|y| {
                std::array::from_fn(|x| {
                    ((weight * past[y][x] + (16 - weight) * future[y][x] + 512) >> 10).clamp(0, 255)
                })
            })
        }
    });
}

#[test]
fn equal_b_weights_preserve_signed_rounding_and_sample_clamps() {
    for bias in (-4096..=20480).step_by(63) {
        let a = std::array::from_fn::<_, 4, _>(|y| std::array::from_fn(|x| bias + 67 * y as i32 - 114 * x as i32));
        let b = std::array::from_fn::<_, 4, _>(|y| std::array::from_fn(|x| 16000 - bias + 517 * x as i32 + 11 * y as i32));
        let expected = std::array::from_fn(|y| std::array::from_fn(|x| {
            ((8 * a[y][x] + 8 * b[y][x] + 512) >> 10).clamp(0, 255)
        }));
        assert_eq!(predict_b_samples(|i| if i == 0 { a } else { b }, 3, 8), expected);
        let single = predict_b_samples(|_| a, 1, 8);
        for weight in 0..=16 {
            assert_eq!(predict_b_samples(|_| a, 3, weight), single);
        }
    }
}

#[inline(always)]
pub(super) fn deduplicate_b_finalists() -> bool {
    crate::preset::hot_tuning().dedup_b_finalists()
}

#[derive(Clone)]
pub(super) struct BPreviewMotion {
    pub(super) b_seed: [BRegionSeed; 2],
    pub(super) b_coarse: Option<CoarseBField>,
}

#[cfg(r388_bands)]
pub(super) enum PreviewMotionTask {
    Coarse(CoarseBField),
    Seed(BRegionSeed),
}

impl BPreviewMotion {
    pub(super) fn estimate<T: Copy + Into<i32> + Sync>(
        source: &[T], visible: [usize; 2], bi: Option<[&Reference; 2]>, stride: usize,
        coarse_source: Option<&[u8]>, role: u8,
    ) -> Self {
        let Some(refs) = bi.filter(|refs| refs.iter().all(|reference| reference.is_complete())) else {
            return Self { b_seed: Default::default(), b_coarse: None };
        };
        let want_seed = b_extra();
        let coarse_settings = b_coarse_search();
        #[cfg(r388_bands)]
        if want_seed {
            let workers = max_band_workers();
            if workers > 1 {
                let use_source_motion = source_motion_roles() & role != 0;
                let distant = distant_b_seeds(role);
                if let Some(settings) = coarse_settings {
                    let mut out = band_pool::run_lpt(3, &[200, 100, 100], workers, &|idx| match idx {
                        0 => PreviewMotionTask::Coarse(CoarseBField::build(
                            source, visible, refs.map(Some), stride, settings,
                            coarse_source, use_source_motion, distant,
                        )),
                        1 => PreviewMotionTask::Seed(b_region_seed(source, visible, refs[0].luma(), stride)),
                        _ => PreviewMotionTask::Seed(b_region_seed(source, visible, refs[1].luma(), stride)),
                    }).into_iter();
                    let Some(PreviewMotionTask::Coarse(coarse)) = out.next() else { unreachable!() };
                    let Some(PreviewMotionTask::Seed(s0)) = out.next() else { unreachable!() };
                    let Some(PreviewMotionTask::Seed(s1)) = out.next() else { unreachable!() };
                    return Self { b_seed: [s0, s1], b_coarse: Some(coarse) };
                }
                let mut out = band_pool::run_lpt(2, &[100, 100], workers, &|idx| {
                    b_region_seed(source, visible, refs[idx].luma(), stride)
                }).into_iter();
                let s0 = out.next().unwrap();
                let s1 = out.next().unwrap();
                return Self { b_seed: [s0, s1], b_coarse: None };
            }
        }
        let b_seed = if want_seed {
            refs.map(|reference| b_region_seed(source, visible, reference.luma(), stride))
        } else {
            Default::default()
        };
        let b_coarse = coarse_settings.map(|settings| {
            CoarseBField::build(source, visible, refs.map(Some), stride, settings,
                coarse_source, source_motion_roles() & role != 0, distant_b_seeds(role))
        });
        Self { b_seed, b_coarse }
    }
}

pub(super) fn reuse_b_preview_motion() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R127_PREVIEW_SEEDS").as_deref() == Ok("1"))
}

pub(super) fn b_cu_split_rate(side: usize, temporal: Option<&TemporalUnit>) -> i64 {
    let [root, child, mask] = crate::scoped_once!([i64; 3], || {
        let raw = crate::preset::tuning_var("R128_B_CU_RATE").unwrap_or_default();
        let mut fields = raw.split(',');
        let root = fields.next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(3).clamp(3, 48);
        let child = fields.next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(root).clamp(3, 48);
        let mask = fields.next().and_then(|n| n.parse::<i64>().ok()).unwrap_or(0) & 3;
        [root, child, mask]
    });
    let eligible = mask == 0 || temporal.is_some_and(|unit| {
        (mask & 1 == 0 || unit.blocks[0].coded() || unit.partition.is_some()
            || unit.transform.as_ref().is_some_and(|tree| tree.coded(0)))
            && (mask & 2 == 0 || unit.lists == 3)
    });
    if !eligible { 3 } else if side == CTU { root } else { child }
}

#[derive(Clone, Copy)]
pub(super) struct PChildSplit {
    pub(super) root: i64,
    pub(super) child: i64,
    pub(super) local: i32,
}

pub(super) fn p_child_split() -> Option<PChildSplit> {
    crate::scoped_once!(Option<PChildSplit>, || {
        let value = crate::preset::tuning_var("R135_P_CHILD_SPLIT").ok()?;
        let mut fields = value.split(',');
        Some(PChildSplit {
            root: fields.next()?.parse::<i64>().ok()?.clamp(3, 48),
            child: fields.next()?.parse::<i64>().ok()?.clamp(3, 48),
            local: fields.next()?.parse::<i32>().ok()?.clamp(0, 1000),
        })
    })
}

pub(super) fn p_root_split_rate() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R129_P_CU_RATE").ok()
        .and_then(|n| n.parse::<i64>().ok()).unwrap_or(3).clamp(3, 12))
}

pub(super) fn b_child_search_radius() -> i16 {
    crate::scoped_once!(i16, || crate::preset::tuning_var("R128_B_CHILD_PROBE").ok()
        .and_then(|n| n.parse::<i16>().ok()).unwrap_or(0).clamp(0, 64))
}

#[derive(Clone, Copy)]
pub(super) struct BTiledQuantization {
    pub(super) variance: i64,
    pub(super) step: u8,
    pub(super) tiles: u8,
}

pub(super) fn b_tiled_quantization(role: u8) -> Option<BTiledQuantization> {
    let (policy, roles) = (crate::scoped_once!(Option<(BTiledQuantization, u8)>, || {
        let raw = crate::preset::tuning_var("R128_B_TILE_AQ").ok()?;
        let mut fields = raw.split(',');
        let variance = fields.next()?.parse::<i64>().ok()?.clamp(1, 16384);
        let step = fields.next()?.parse::<u8>().ok()?.min(3);
        let tiles = fields.next()?.parse::<u8>().ok()?.clamp(1, 4);
        let roles = fields.next()?.parse::<u8>().ok()? & 12;
        Some((BTiledQuantization { variance, step, tiles }, roles))
    }))?;
    (roles & role != 0).then_some(policy)
}

#[derive(Clone, Copy)]
pub(super) struct BActivityRelease {
    pub(super) activity: u32,
    pub(super) prediction_mse: u32,
    pub(super) steps: u8,
}

#[derive(Clone, Copy)]
pub(super) struct BContrastQuantization {
    pub(super) variance: i64,
    pub(super) step: u8,
    pub(super) rate_percent: i64,
}

pub(super) fn b_contrast_quantization(role: u8) -> Option<BContrastQuantization> {
    let (settings, roles) = (crate::scoped_once!(Option<(BContrastQuantization, u8)>, || {
        let raw = crate::preset::tuning_var("R127_B_CONTRAST").ok()?;
        let mut fields = raw.split(',');
        let variance = fields.next()?.parse::<i64>().ok()?.clamp(1, 16384);
        let step = fields.next()?.parse::<u8>().ok()?.min(3);
        let rate_percent = fields.next()?.parse::<i64>().ok()?.clamp(50, 300);
        let roles = fields.next()?.parse::<u8>().ok()? & 12;
        Some((BContrastQuantization { variance, step, rate_percent }, roles))
    }))?;
    (roles & role != 0).then_some(settings)
}

pub(super) fn b_activity_release(role: u8) -> Option<BActivityRelease> {
    let (setting, roles) = (crate::scoped_once!(Option<(BActivityRelease, u8)>, || {
        let settings = crate::preset::tuning_var("R120_B_AQ").ok()?;
        let mut fields = settings.split(',');
        Some((BActivityRelease {
            activity: fields.next()?.parse::<u32>().ok()?.min(383),
            prediction_mse: fields.next()?.parse::<u32>().ok()?.min(1000),
            steps: fields.next()?.parse::<u8>().ok()?.min(2),
        }, fields.next()?.parse::<u8>().ok()?))
    }))?;
    (roles & role & 12 != 0).then_some(setting)
}

pub(super) fn anchor_activity_release(span: u32) -> Option<BActivityRelease> {
    let (setting, maximum_span) = (crate::scoped_once!(Option<(BActivityRelease, u32)>, || {
        let value = crate::preset::tuning_var("R169_ANCHOR_RELEASE").ok()?;
        let mut fields = value.split(',');
        Some((BActivityRelease {
            activity: fields.next()?.parse::<u32>().ok()?.min(383),
            prediction_mse: fields.next()?.parse::<u32>().ok()?.clamp(1, 1000),
            steps: fields.next()?.parse::<u8>().ok()?.clamp(1, 2),
        }, fields.next()?.parse::<u32>().ok()?.clamp(1, 32)))
    }))?;
    (1..=maximum_span).contains(&span).then_some(setting)
}

pub(super) fn compound_anchor_refit(span: u8) -> u8 {
    let policy = (&crate::scoped_once!(Option<(u8, std::ops::RangeInclusive<u8>)>, || {
        let value = crate::preset::tuning_var("R169_COMPOUND_REFIT").ok()?;
        let mut fields = value.split(',');
        let tools = fields.next()?.parse::<u8>().ok()? & 15;
        let minimum = fields.next().and_then(|s| s.parse::<u8>().ok()).unwrap_or(1).clamp(1, 32);
        let maximum = fields.next().and_then(|s| s.parse::<u8>().ok()).unwrap_or(32).clamp(minimum, 32);
        Some((tools, minimum..=maximum))
    }));
    policy.as_ref().filter(|(_, spans)| spans.contains(&span)).map_or(0, |(tools, _)| *tools)
}

pub(super) fn anchor_picture_rate(poc: u8) -> Option<i64> {
    crate::scoped_once_with!(
        Option<[i64; 256]>,
        || {
            let raw = crate::preset::tuning_var("R316_ANCHOR_RD").ok()?;
            let mut rates = [0; 256];
            for entry in raw.split(',') {
                let (position, rate) = entry.split_once(':').expect("anchor picture and rate");
                let position: u8 = position.parse().expect("anchor picture number");
                let rate: i64 = rate.parse().expect("anchor rate percentage");
                assert!((2..=300).contains(&rate) && rates[usize::from(position)] == 0);
                rates[usize::from(position)] = rate;
            }
            Some(rates)
        },
        |rates| {
            let rate = rates.as_ref()?[usize::from(poc)];
            (rate != 0).then_some(rate)
        }
    )
}

#[cfg(r329_anchor_qp_floor)]
pub(super) fn initial_anchor_qp_floor(poc: u8) -> u8 {
    crate::scoped_once_with!(
        [u8; 256],
        || {
            let mut floors = [0; 256];
            if let Ok(settings) = crate::preset::tuning_var("R329_ANCHOR_QP_FLOOR") {
                for setting in settings.split(',') {
                    let (picture, qp) = setting.split_once(':').expect("anchor picture and initial QP floor");
                    let picture = usize::from(picture.parse::<u8>().expect("anchor picture number"));
                    let qp = qp.parse::<u8>().expect("anchor QP");
                    assert!(picture != 0 && (1..=51).contains(&qp) && floors[picture] == 0);
                    floors[picture] = qp;
                }
            }
            floors
        },
        |floors| floors[usize::from(poc)]
    )
}

#[cfg(r329_anchor_qp_floor)]
pub(super) fn initial_anchor_qp_tiles(visible: [usize; 2]) -> Option<&'static OmissionReuseMap> {
    static MAP: OnceLock<Option<OmissionReuseMap>> = OnceLock::new();
    let map = MAP.get_or_init(|| OmissionReuseMap::read("R329_ANCHOR_QP_TILES", visible, false, false)).as_ref()?;
    assert_eq!(map.visible, visible, "initial anchor QP tile map dimensions");
    Some(map)
}

pub(super) fn anchor_rate_override(span: u32) -> Option<i64> {
    let (percent, maximum_span) = (crate::scoped_once!(Option<(i64, u32)>, || {
        let value = crate::preset::tuning_var("R169_ANCHOR_RATE").ok()?;
        let (percent, maximum_span) = value.split_once(',')?;
        Some((percent.parse::<i64>().ok()?.clamp(2, 300),
            maximum_span.parse::<u32>().ok()?.clamp(1, 32)))
    }))?;
    (1..=maximum_span).contains(&span).then_some(percent)
}

pub(super) fn sao_merge_settings(role: u8) -> Option<i64> {
    let value = (&crate::scoped_once!(Option<(u8, i64)>, || {
        let raw = crate::preset::tuning_var("R132_SAO_MERGE").ok()?;
        let (roles, loss) = raw.split_once(',')?;
        Some((roles.parse::<u8>().ok()? & 15, loss.parse::<i64>().ok()?.clamp(0, 256)))
    }));
    value.filter(|(roles, _)| roles & role != 0).map(|(_, loss)| loss)
}

pub(super) fn b_sao_penalty(role: u8) -> i64 {
    let value = (&crate::scoped_once!(Option<(i64, u8)>, || {
        let raw = crate::preset::tuning_var("R132_B_SAO_PENALTY").ok()?;
        let (percent, roles) = raw.split_once(',')?;
        Some((percent.parse::<i64>().ok()?.clamp(0, 1600), roles.parse::<u8>().ok()? & 12))
    }));
    value.filter(|(_, roles)| roles & role != 0).map_or(100, |(percent, _)| percent)
}

pub(super) fn b_sao_rate(role: u8) -> i64 {
    let control = (&crate::scoped_once!(Option<(i64, u8)>, || {
        let raw = crate::preset::tuning_var("R120_B_SAO").ok()?;
        let (factor, mask) = raw.split_once(',')?;
        Some((factor.parse::<i64>().ok()?.clamp(1, 32), mask.parse::<u8>().ok()?))
    }));
    control.filter(|(_, mask)| mask & role & 12 != 0).map_or(1, |(factor, _)| factor)
}

pub(super) fn uniform_video_qp() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R118_FLAT_QP").as_deref() == Ok("1"))
}

pub(super) fn texture_qp_setting(role: u8) -> Option<(u32, u8)> {
    let (minimum, delta, roles) = (crate::scoped_once!(Option<(u32, u8, u8)>, || {
        let input = crate::preset::tuning_var("R118_AQ_DETAIL").ok()?;
        let mut fields = input.split(',');
        let minimum = fields.next()?.parse::<u32>().ok()?.clamp(3, 31);
        let delta = fields.next()?.parse::<u8>().ok()?.min(6);
        let roles = fields.next().map_or(Some(15), |value| value.parse::<u8>().ok())?;
        Some((minimum, delta, roles))
    }))?;
    (roles & role != 0).then_some((minimum, delta))
}

pub(super) fn rd_weight_percent(role: u8) -> Option<i64> {
    let per_role = crate::scoped_once!(Option<[i64; 4]>, || {
        let value = crate::preset::tuning_var("R496_ROLE_RD_WEIGHT").ok()?;
        let mut fields = value.split(',');
        let idr = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        let anchor = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        let retained = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        let leaf = fields.next()?.parse::<i64>().ok()?.clamp(2, 300);
        Some([idr, anchor, retained, leaf])
    });
    if let Some(weights) = per_role {
        return match role {
            1 => Some(weights[0]),
            2 => Some(weights[1]),
            4 => Some(weights[2]),
            8 => Some(weights[3]),
            _ => None,
        };
    }
    let (rate, roles) = (crate::scoped_once!(Option<(i64, u8)>, || {
        let value = crate::preset::tuning_var("R124_RD_WEIGHT").ok()?;
        let (rate, roles) = value.split_once(',')?;
        Some((rate.parse::<i64>().ok()?.clamp(2, 300), roles.parse::<u8>().ok()? & 15))
    }))?;
    (roles & role != 0).then_some(rate)
}

pub(super) fn inter_rate_scale() -> i64 {
    crate::scoped_once!(i64, || crate::preset::tuning_var("R118_INTER_RATE").ok()
        .and_then(|value| value.parse::<i64>().ok()).unwrap_or(100).clamp(50, 300))
}

pub(super) fn b_deblock_active() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_B_DEBLOCK").as_deref() == Ok("1"))
}

pub(super) fn b_low_activity_delta() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R117_B_AQ_LOW").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(2).min(4))
}

pub(super) fn b_leaf_activity_delta() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R119_B_LEAF_AQ_LOW").ok().and_then(|v| v.parse::<u8>().ok())
        .unwrap_or_else(b_low_activity_delta).min(4))
}

pub(super) fn b_inter_only() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_B_INTER_ONLY").as_deref() == Ok("1"))
}

#[inline(always)]
pub(super) fn residual_suffix_strength() -> i64 {
    crate::preset::hot_tuning().residual_suffix_strength()
}
