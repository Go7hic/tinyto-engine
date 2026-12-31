use crate::{
    encode::{EncodedBlock, LoopFilters, SourcePlanes},
    DecodeError,
};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

mod cdef;
mod deblock;
pub(in crate::encode) mod wiener;

pub(in crate::encode) use wiener::{LrCoder, RestorationPlan};

pub(super) struct Cdef {
    pub(super) damping: u8,
    pub(super) luma: [u8; 2],
    pub(super) chroma: [u8; 2],
}

pub(super) struct Filters {
    pub(super) levels: [u8; 4],
    pub(super) sharpness: u8,
    pub(super) cdef: Option<Cdef>,
    pub(super) restoration: Option<RestorationPlan>,
}

fn plane_sse(pixels: &[[u16; 3]], src: &[i16], [vis_w, vis_h]: [usize; 2], stride: usize, plane: usize) -> u64 {
    let mut sse = 0u64;
    for y in 0..vis_h {
        let base = y * stride;
        for x in 0..vis_w {
            let at = base + x;
            let d = i32::from(pixels[at][plane]) - i32::from(src[at]);
            sse += (d * d) as u64;
        }
    }
    sse
}

/// Closed-loop MSE-optimal search over AV1 frame-level deblocking and CDEF parameters.
///
/// Mutates `recon` in place to hold the optimally deblocked pixels during search.
#[allow(clippy::too_many_arguments)]
pub(in crate::encode) fn optimize_loop_filters(
    source: &SourcePlanes,
    recon: &mut [[u16; 3]],
    blocks: &[EncodedBlock],
    visible: [usize; 2],
    padded: [usize; 2],
    depth: u8,
    qindex: u8,
    base: LoopFilters,
) -> LoopFilters {
    let stride = padded[0];
    let mut best = base;

    // 1. Optimize luma vertical deblocking + sharpness jointly (parallel over candidates).
    let base_sse = plane_sse(recon, &source.y, visible, stride, 0);
    let max_lvl = ((u32::from(qindex) / 2) + 8).min(63) as u8;
    let coarse_levels: [u8; 9] = [2, 4, 7, 11, 16, 22, 30, 40, 52];
    let mut yv_cands = Vec::with_capacity(36);
    for &sharp in &[0u8, 1, 2, 4] {
        for &lvl in &coarse_levels {
            if lvl <= max_lvl {
                yv_cands.push((sharp, lvl));
            }
        }
    }
    let eval_yv = |scratch: &mut Vec<[u16; 3]>, &(sharp, lvl): &(u8, u8)| {
        scratch.copy_from_slice(recon);
        deblock::apply_plane_dir(scratch, visible, stride, depth, blocks, 0, true, lvl, sharp);
        (plane_sse(scratch, &source.y, visible, stride, 0), sharp, lvl)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let yv_coarse = yv_cands
        .par_iter()
        .map_init(|| recon.to_vec(), eval_yv)
        .min_by_key(|x| x.0);
    #[cfg(target_arch = "wasm32")]
    let yv_coarse = {
        let mut scratch = recon.to_vec();
        yv_cands.iter().map(|c| eval_yv(&mut scratch, c)).min_by_key(|x| x.0)
    };
    let (mut best_sse, best_sharp, mut best_y_v) = match yv_coarse {
        Some((sse, sharp, lvl)) if sse < base_sse => (sse, sharp, lvl),
        _ => (base_sse, 0u8, 0u8),
    };
    // Fine refine y_v around best_y_v.
    let lo = best_y_v.saturating_sub(3);
    let hi = best_y_v.saturating_add(3).min(max_lvl);
    let fine_yv: Vec<u8> = (lo..=hi).filter(|&l| l != best_y_v).collect();
    if !fine_yv.is_empty() {
        let eval_f = |scratch: &mut Vec<[u16; 3]>, &lvl: &u8| {
            scratch.copy_from_slice(recon);
            deblock::apply_plane_dir(scratch, visible, stride, depth, blocks, 0, true, lvl, best_sharp);
            (plane_sse(scratch, &source.y, visible, stride, 0), lvl)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let best_f = fine_yv.par_iter().map_init(|| recon.to_vec(), eval_f).min_by_key(|x| x.0);
        #[cfg(target_arch = "wasm32")]
        let best_f = {
            let mut scratch = recon.to_vec();
            fine_yv.iter().map(|l| eval_f(&mut scratch, l)).min_by_key(|x| x.0)
        };
        if let Some((sse, lvl)) = best_f {
            if sse < best_sse {
                best_sse = sse;
                best_y_v = lvl;
            }
        }
    }
    deblock::apply_plane_dir(recon, visible, stride, depth, blocks, 0, true, best_y_v, best_sharp);

    // 2. Optimize luma horizontal deblocking (parallel).
    let yh_cands: Vec<u8> = coarse_levels.iter().copied().filter(|&l| l <= max_lvl).collect();
    let eval_yh = |scratch: &mut Vec<[u16; 3]>, &lvl: &u8| {
        scratch.copy_from_slice(recon);
        deblock::apply_plane_dir(scratch, visible, stride, depth, blocks, 0, false, lvl, best_sharp);
        (plane_sse(scratch, &source.y, visible, stride, 0), lvl)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let yh_coarse = yh_cands.par_iter().map_init(|| recon.to_vec(), eval_yh).min_by_key(|x| x.0);
    #[cfg(target_arch = "wasm32")]
    let yh_coarse = {
        let mut scratch = recon.to_vec();
        yh_cands.iter().map(|l| eval_yh(&mut scratch, l)).min_by_key(|x| x.0)
    };
    let (mut best_yh_sse, mut best_y_h) = match yh_coarse {
        Some((sse, lvl)) if sse < best_sse => (sse, lvl),
        _ => (best_sse, 0u8),
    };
    let lo = best_y_h.saturating_sub(3);
    let hi = best_y_h.saturating_add(3).min(max_lvl);
    let fine_yh: Vec<u8> = (lo..=hi).filter(|&l| l != best_y_h).collect();
    if !fine_yh.is_empty() {
        #[cfg(not(target_arch = "wasm32"))]
        let best_f = fine_yh.par_iter().map_init(|| recon.to_vec(), eval_yh).min_by_key(|x| x.0);
        #[cfg(target_arch = "wasm32")]
        let best_f = {
            let mut scratch = recon.to_vec();
            fine_yh.iter().map(|l| eval_yh(&mut scratch, l)).min_by_key(|x| x.0)
        };
        if let Some((sse, lvl)) = best_f {
            if sse < best_yh_sse {
                best_yh_sse = sse;
                best_y_h = lvl;
            }
        }
    }
    let _ = best_yh_sse;
    deblock::apply_plane_dir(recon, visible, stride, depth, blocks, 0, false, best_y_h, best_sharp);

    // 3. Optimize U and V deblocking (only coded in AV1 when y_v | y_h != 0).
    let (mut best_u, mut best_v) = (0u8, 0u8);
    if !source.mono && (best_y_v | best_y_h) != 0 {
        let c_coarse: Vec<u8> = [2u8, 5, 9, 14, 21, 30, 42]
            .into_iter()
            .filter(|&l| l <= max_lvl)
            .collect();
        for (plane, src_plane, best_c) in [
            (1usize, &source.u, &mut best_u),
            (2usize, &source.v, &mut best_v),
        ] {
            let base_c_sse = plane_sse(recon, src_plane, visible, stride, plane);
            let eval_c = |scratch: &mut Vec<[u16; 3]>, &lvl: &u8| {
                scratch.copy_from_slice(recon);
                deblock::apply_plane_dir(scratch, visible, stride, depth, blocks, plane, true, lvl, best_sharp);
                deblock::apply_plane_dir(scratch, visible, stride, depth, blocks, plane, false, lvl, best_sharp);
                (plane_sse(scratch, src_plane, visible, stride, plane), lvl)
            };
            #[cfg(not(target_arch = "wasm32"))]
            let c0 = c_coarse.par_iter().map_init(|| recon.to_vec(), eval_c).min_by_key(|x| x.0);
            #[cfg(target_arch = "wasm32")]
            let c0 = {
                let mut scratch = recon.to_vec();
                c_coarse.iter().map(|l| eval_c(&mut scratch, l)).min_by_key(|x| x.0)
            };
            let (mut b_sse, mut b_lvl) = match c0 {
                Some((sse, lvl)) if sse < base_c_sse => (sse, lvl),
                _ => (base_c_sse, 0u8),
            };
            let lo = b_lvl.saturating_sub(2);
            let hi = b_lvl.saturating_add(2).min(max_lvl);
            let fine_c: Vec<u8> = (lo..=hi).filter(|&l| l != b_lvl).collect();
            if !fine_c.is_empty() {
                #[cfg(not(target_arch = "wasm32"))]
                let cf = fine_c.par_iter().map_init(|| recon.to_vec(), eval_c).min_by_key(|x| x.0);
                #[cfg(target_arch = "wasm32")]
                let cf = {
                    let mut scratch = recon.to_vec();
                    fine_c.iter().map(|l| eval_c(&mut scratch, l)).min_by_key(|x| x.0)
                };
                if let Some((sse, lvl)) = cf {
                    if sse < b_sse {
                        b_sse = sse;
                        b_lvl = lvl;
                    }
                }
            }
            let _ = b_sse;
            deblock::apply_plane_dir(recon, visible, stride, depth, blocks, plane, true, b_lvl, best_sharp);
            deblock::apply_plane_dir(recon, visible, stride, depth, blocks, plane, false, b_lvl, best_sharp);
            *best_c = b_lvl;
        }
    }

    best.y_v = u32::from(best_y_v);
    best.y_h = u32::from(best_y_h);
    best.u = u32::from(best_u);
    best.v = u32::from(best_v);
    best.sharpness = u32::from(best_sharp);

    // 4. Optimize CDEF on the optimally deblocked pixels (parallel over candidates).
    if best.cdef {
        let dirs = Cdef::precompute_dirs(recon, padded, depth, blocks);
        let default_damp = (qindex / 64 + 3).clamp(3, 6);
        let step_coarse = if padded[0] * padded[1] > 128 * 128 { 2 } else { 1 };
        let mut cands = Vec::with_capacity(48);
        cands.push((default_damp, 0u8, 0u8));
        for damp in default_damp.saturating_sub(1).max(3)..=(default_damp + 1).min(6) {
            for &pri in &[1u8, 2, 3, 5, 8, 12] {
                for &sec in &[0u8, 1, 2] {
                    cands.push((damp, pri, sec));
                }
            }
        }
        let eval_y = |&(damp, pri, sec): &(u8, u8, u8)| {
            (
                Cdef::eval_luma_sse(
                    recon, &source.y, visible, padded, depth, &dirs, damp, pri, sec, step_coarse,
                ),
                damp,
                pri,
                sec,
            )
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (_, best_damp, best_yp0, _) =
            cands.par_iter().map(eval_y).min_by_key(|x| x.0).unwrap();
        #[cfg(target_arch = "wasm32")]
        let (_, best_damp, best_yp0, _) =
            cands.iter().map(eval_y).min_by_key(|x| x.0).unwrap();

        // Full-resolution refinement around (best_damp, best_yp0).
        let plo = best_yp0.saturating_sub(2);
        let phi = best_yp0.saturating_add(2).min(15);
        let mut fine_y = Vec::with_capacity(20);
        for pri in plo..=phi {
            for sec in 0u8..=3 {
                fine_y.push((pri, sec));
            }
        }
        let eval_y_fine = |&(pri, sec): &(u8, u8)| {
            (
                Cdef::eval_luma_sse(
                    recon, &source.y, visible, padded, depth, &dirs, best_damp, pri, sec, 1,
                ),
                pri,
                sec,
            )
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (_, best_yp, best_ys) = fine_y.par_iter().map(eval_y_fine).min_by_key(|x| x.0).unwrap();
        #[cfg(target_arch = "wasm32")]
        let (_, best_yp, best_ys) = fine_y.iter().map(eval_y_fine).min_by_key(|x| x.0).unwrap();

        best.cdef_damping = u32::from(best_damp - 3);
        best.cdef_y_pri = u32::from(best_yp);
        best.cdef_y_sec = u32::from(best_ys);

        if !source.mono {
            let mut c_cands = Vec::with_capacity(22);
            c_cands.push((0u8, 0u8));
            for &pri in &[1u8, 2, 3, 5, 8, 12] {
                for &sec in &[0u8, 1, 2] {
                    c_cands.push((pri, sec));
                }
            }
            let eval_c = |&(pri, sec): &(u8, u8)| {
                (
                    Cdef::eval_chroma_sse(
                        recon, &source.u, &source.v, visible, padded, depth, &dirs, best_damp, pri,
                        sec, step_coarse,
                    ),
                    pri,
                    sec,
                )
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (_, cp0, _) = c_cands.par_iter().map(eval_c).min_by_key(|x| x.0).unwrap();
            #[cfg(target_arch = "wasm32")]
            let (_, cp0, _) = c_cands.iter().map(eval_c).min_by_key(|x| x.0).unwrap();

            let plo = cp0.saturating_sub(1);
            let phi = cp0.saturating_add(2).min(15);
            let mut fine_c = Vec::with_capacity(16);
            for pri in plo..=phi {
                for sec in 0u8..=3 {
                    fine_c.push((pri, sec));
                }
            }
            let eval_c_fine = |&(pri, sec): &(u8, u8)| {
                (
                    Cdef::eval_chroma_sse(
                        recon, &source.u, &source.v, visible, padded, depth, &dirs, best_damp, pri,
                        sec, 1,
                    ),
                    pri,
                    sec,
                )
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (_, best_cp, best_cs) =
                fine_c.par_iter().map(eval_c_fine).min_by_key(|x| x.0).unwrap();
            #[cfg(target_arch = "wasm32")]
            let (_, best_cp, best_cs) =
                fine_c.iter().map(eval_c_fine).min_by_key(|x| x.0).unwrap();
            best.cdef_uv_pri = u32::from(best_cp);
            best.cdef_uv_sec = u32::from(best_cs);
        }
    }

    // 5. Apply optimal CDEF (preserving pre-CDEF deblocked pixels) and optimize Wiener restoration.
    let pre_cdef = recon.to_vec();
    if best.cdef {
        let cdef = Cdef {
            damping: best.cdef_damping as u8 + 3,
            luma: [best.cdef_y_pri as u8, best.cdef_y_sec as u8],
            chroma: [best.cdef_uv_pri as u8, best.cdef_uv_sec as u8],
        };
        let _ = cdef.apply(recon, padded, depth, blocks);
    }
    best.restoration = wiener::optimize_restoration(
        source,
        recon,
        &pre_cdef,
        visible,
        stride,
        depth,
        qindex,
    );
    best
}

impl Filters {
    pub(super) fn apply(
        &self,
        pixels: &mut [[u16; 3]],
        visible: [usize; 2],
        padded: [usize; 2],
        depth: u8,
        blocks: &[EncodedBlock],
    ) -> Result<(), DecodeError> {
        deblock::apply(
            pixels,
            visible,
            padded,
            depth,
            blocks,
            self.levels,
            self.sharpness,
        );
        let pre_cdef = self.restoration.as_ref().map(|_| pixels.to_vec());
        if let Some(cdef) = &self.cdef {
            cdef.apply(pixels, padded, depth, blocks)?;
        }
        if let (Some(lr), Some(deblocked)) = (&self.restoration, &pre_cdef) {
            lr.apply_frame(pixels, deblocked, visible, padded[0], depth);
        }
        Ok(())
    }
}
