use super::{
    cbrtf_fast_3x4_neon, srgb_eotf_neon, K_B0, K_M00, K_M01, K_M02, K_M10, K_M11, K_M12,
    K_M20, K_M21, K_M22, YUV_CB_B, YUV_CB_G, YUV_CR_G, YUV_CR_R, YUV_INV_219,
};
use std::arch::aarch64::*;

pub(super) const DS_NONE: u8 = 0;
pub(super) const DS_STORE_EVEN: u8 = 1;
pub(super) const DS_FINISH_ODD: u8 = 2;
pub(super) const DS_DUP_EVEN: u8 = 3;

const TILE_BLOCKS: usize = 8; // 8 * 8 = 64 pixels per L1-resident tile (768 B)

#[repr(align(16))]
struct AlignedTile([f32; 3 * TILE_BLOCKS * 8]);

#[inline(always)]
#[allow(unused_unsafe)]
unsafe fn upsample_chroma_8(
    c0_ptr: *const u8,
    c1_ptr: *const u8,
    c2048: int32x4_t,
) -> (float32x4_t, float32x4_t) {
    unsafe {
        let a = vmovl_u8(vld1_u8(c0_ptr));
        let b = vmovl_u8(vld1_u8(c1_ptr));
        // v[k] = 3 * c0[k] + c1[k], max = 1020 (fits in u16).
        let v = vaddq_u16(vaddq_u16(vaddq_u16(a, a), a), b);
        let v_l = vget_low_u16(v);
        let v_m = vget_low_u16(vextq_u16::<1>(v, v));
        let v_r = vget_low_u16(vextq_u16::<2>(v, v));
        // 3 * v_m + v_l and 3 * v_m + v_r, max = 4080 (fits in u16).
        let m3 = vadd_u16(vadd_u16(v_m, v_m), v_m);
        let even = vadd_u16(m3, v_l);
        let odd = vadd_u16(m3, v_r);
        let z0 = vzip1_u16(even, odd);
        let z1 = vzip2_u16(even, odd);
        let f0 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(z0)), c2048));
        let f1 = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(z1)), c2048));
        (f0, f1)
    }
}

/// Stage 1: BT.709 bilinear YUV420 -> planar sRGB `[0, 1]` into an L1 stack tile.
/// Uses only 11 NEON constants (zero register spills).
#[inline(never)]
#[allow(clippy::too_many_arguments, unused_unsafe)]
unsafe fn yuv_to_srgb_tile(
    y_ptr: *const u8,
    cb0_ptr: *const u8,
    cb1_ptr: *const u8,
    cr0_ptr: *const u8,
    cr1_ptr: *const u8,
    r_out: *mut f32,
    g_out: *mut f32,
    b_out: *mut f32,
    blocks: usize,
) {
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let c16 = vdupq_n_f32(16.0);
        let inv_219 = vdupq_n_f32(YUV_INV_219);
        let cr_r = vdupq_n_f32(YUV_CR_R);
        let cb_g = vdupq_n_f32(YUV_CB_G);
        let cr_g = vdupq_n_f32(YUV_CR_G);
        let cb_b = vdupq_n_f32(YUV_CB_B);
        let c2048 = vdupq_n_s32(2048);

        for blk in 0..blocks {
            let c_off = blk * 4;
            let x_off = blk * 8;

            let y_u16 = vmovl_u8(vld1_u8(y_ptr.add(x_off)));
            let y0_f = vcvtq_f32_u32(vmovl_u16(vget_low_u16(y_u16)));
            let y1_f = vcvtq_f32_u32(vmovl_u16(vget_high_u16(y_u16)));
            let yf0 = vminnmq_f32(
                vmaxnmq_f32(vmulq_f32(vsubq_f32(y0_f, c16), inv_219), zero),
                one,
            );
            let yf1 = vminnmq_f32(
                vmaxnmq_f32(vmulq_f32(vsubq_f32(y1_f, c16), inv_219), zero),
                one,
            );

            let (cb0_f, cb1_f) =
                upsample_chroma_8(cb0_ptr.add(c_off), cb1_ptr.add(c_off), c2048);
            let (cr0_f, cr1_f) =
                upsample_chroma_8(cr0_ptr.add(c_off), cr1_ptr.add(c_off), c2048);

            // Strict IEEE-754 non-FMA, exact left-to-right order matching scalar reference.
            let r0 = vminnmq_f32(
                vmaxnmq_f32(vaddq_f32(yf0, vmulq_f32(cr_r, cr0_f)), zero),
                one,
            );
            let g0 = vminnmq_f32(
                vmaxnmq_f32(
                    vaddq_f32(
                        vaddq_f32(yf0, vmulq_f32(cb_g, cb0_f)),
                        vmulq_f32(cr_g, cr0_f),
                    ),
                    zero,
                ),
                one,
            );
            let b0 = vminnmq_f32(
                vmaxnmq_f32(vaddq_f32(yf0, vmulq_f32(cb_b, cb0_f)), zero),
                one,
            );

            let r1 = vminnmq_f32(
                vmaxnmq_f32(vaddq_f32(yf1, vmulq_f32(cr_r, cr1_f)), zero),
                one,
            );
            let g1 = vminnmq_f32(
                vmaxnmq_f32(
                    vaddq_f32(
                        vaddq_f32(yf1, vmulq_f32(cb_g, cb1_f)),
                        vmulq_f32(cr_g, cr1_f),
                    ),
                    zero,
                ),
                one,
            );
            let b1 = vminnmq_f32(
                vmaxnmq_f32(vaddq_f32(yf1, vmulq_f32(cb_b, cb1_f)), zero),
                one,
            );

            vst1q_f32(r_out.add(x_off), r0);
            vst1q_f32(r_out.add(x_off + 4), r1);
            vst1q_f32(g_out.add(x_off), g0);
            vst1q_f32(g_out.add(x_off + 4), g1);
            vst1q_f32(b_out.add(x_off), b0);
            vst1q_f32(b_out.add(x_off + 4), b1);
        }
    }
}

/// Stage 3: Planar LinearRGB tile -> optional 2x2 Scale-1 downscale + positive planar XYB.
/// Keeps all XYB matrix constants in registers and interleaves 3-channel NEON `cbrtf`.
#[inline(never)]
#[allow(clippy::too_many_arguments, unused_unsafe)]
unsafe fn lin_to_xyb_and_downscale_tile<const DS: u8>(
    r_in: *const f32,
    g_in: *const f32,
    b_in: *const f32,
    o0_ptr: *mut f32,
    o1_ptr: *mut f32,
    o2_ptr: *mut f32,
    s0_ptr: *mut f32,
    s1_ptr: *mut f32,
    s2_ptr: *mut f32,
    next_row_ptr: *mut [f32; 3],
    blocks: usize,
    absorb: f32,
) {
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let half = vdupq_n_f32(0.5);
        let quarter = vdupq_n_f32(0.25);

        let km00 = vdupq_n_f32(K_M00);
        let km01 = vdupq_n_f32(K_M01);
        let km02 = vdupq_n_f32(K_M02);
        let km10 = vdupq_n_f32(K_M10);
        let km11 = vdupq_n_f32(K_M11);
        let km12 = vdupq_n_f32(K_M12);
        let km20 = vdupq_n_f32(K_M20);
        let km21 = vdupq_n_f32(K_M21);
        let km22 = vdupq_n_f32(K_M22);
        let kb0 = vdupq_n_f32(K_B0);
        let v_absorb = vdupq_n_f32(absorb);
        let c14 = vdupq_n_f32(14.0);
        let c042 = vdupq_n_f32(0.42);
        let c001 = vdupq_n_f32(0.01);
        let c055 = vdupq_n_f32(0.55);

        macro_rules! store_xyb_x4 {
            ($r:expr, $g:expr, $b:expr, $off:expr) => {{
                let off = $off;
                let m0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km02, $b), km01, $g), km00, $r);
                let m1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km12, $b), km11, $g), km10, $r);
                let m2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km22, $b), km21, $g), km20, $r);

                let m0 = vbslq_f32(vcltq_f32(m0, zero), zero, m0);
                let m1 = vbslq_f32(vcltq_f32(m1, zero), zero, m1);
                let m2 = vbslq_f32(vcltq_f32(m2, zero), zero, m2);

                let (c0, c1, c2) = cbrtf_fast_3x4_neon(m0, m1, m2);
                let m0 = vaddq_f32(c0, v_absorb);
                let m1 = vaddq_f32(c1, v_absorb);
                let m2 = vaddq_f32(c2, v_absorb);

                let x_val = vmulq_f32(half, vsubq_f32(m0, m1));
                let y_val = vmulq_f32(half, vaddq_f32(m0, m1));

                let ox = vfmaq_f32(c042, x_val, c14);
                let oy = vaddq_f32(y_val, c001);
                let ob = vaddq_f32(vsubq_f32(m2, y_val), c055);

                vst1q_f32(o0_ptr.add(off), ox);
                vst1q_f32(o1_ptr.add(off), oy);
                vst1q_f32(o2_ptr.add(off), ob);
            }};
        }

        for blk in 0..blocks {
            let c_off = blk * 4;
            let x_off = blk * 8;

            let r0_lin = vld1q_f32(r_in.add(x_off));
            let r1_lin = vld1q_f32(r_in.add(x_off + 4));
            let g0_lin = vld1q_f32(g_in.add(x_off));
            let g1_lin = vld1q_f32(g_in.add(x_off + 4));
            let b0_lin = vld1q_f32(b_in.add(x_off));
            let b1_lin = vld1q_f32(b_in.add(x_off + 4));

            if DS != DS_NONE {
                let re = vuzp1q_f32(r0_lin, r1_lin);
                let ro = vuzp2q_f32(r0_lin, r1_lin);
                let ge = vuzp1q_f32(g0_lin, g1_lin);
                let go = vuzp2q_f32(g0_lin, g1_lin);
                let be = vuzp1q_f32(b0_lin, b1_lin);
                let bo = vuzp2q_f32(b0_lin, b1_lin);

                if DS == DS_STORE_EVEN {
                    vst1q_f32(s0_ptr.add(c_off), vaddq_f32(vaddq_f32(zero, re), ro));
                    vst1q_f32(s1_ptr.add(c_off), vaddq_f32(vaddq_f32(zero, ge), go));
                    vst1q_f32(s2_ptr.add(c_off), vaddq_f32(vaddq_f32(zero, be), bo));
                } else if DS == DS_FINISH_ODD {
                    let s0 = vld1q_f32(s0_ptr.add(c_off));
                    let s1 = vld1q_f32(s1_ptr.add(c_off));
                    let s2 = vld1q_f32(s2_ptr.add(c_off));
                    let dr = vmulq_f32(vaddq_f32(vaddq_f32(s0, re), ro), quarter);
                    let dg = vmulq_f32(vaddq_f32(vaddq_f32(s1, ge), go), quarter);
                    let db = vmulq_f32(vaddq_f32(vaddq_f32(s2, be), bo), quarter);
                    vst3q_f32(
                        next_row_ptr.add(c_off).cast::<f32>(),
                        float32x4x3_t(dr, dg, db),
                    );
                } else if DS == DS_DUP_EVEN {
                    let sr = vaddq_f32(vaddq_f32(zero, re), ro);
                    let sg = vaddq_f32(vaddq_f32(zero, ge), go);
                    let sb = vaddq_f32(vaddq_f32(zero, be), bo);
                    let dr = vmulq_f32(vaddq_f32(vaddq_f32(sr, re), ro), quarter);
                    let dg = vmulq_f32(vaddq_f32(vaddq_f32(sg, ge), go), quarter);
                    let db = vmulq_f32(vaddq_f32(vaddq_f32(sb, be), bo), quarter);
                    vst3q_f32(
                        next_row_ptr.add(c_off).cast::<f32>(),
                        float32x4x3_t(dr, dg, db),
                    );
                }
            }

            store_xyb_x4!(r0_lin, g0_lin, b0_lin, x_off);
            store_xyb_x4!(r1_lin, g1_lin, b1_lin, x_off + 4);
        }
    }
}

/// Fuses BT.709 bilinear YUV420 -> sRGB -> LinearRGB -> positive planar XYB
/// and optional 2x2 Scale-1 LinearRGB downscaling over interior chroma columns
/// `cx = 1, 5, 9, ...` while `cx + 7 <= cw` (8 luma pixels per block, up to 64
/// pixels per L1-resident tile so each stage fits cleanly in 32 NEON registers).
/// Returns the first `cx` not processed (`>= 1`, `<= cw`).
#[allow(clippy::too_many_arguments, unused_unsafe)]
pub(super) unsafe fn process_interior_row<const DS: u8>(
    y_ptr: *const u8,
    cb0_ptr: *const u8,
    cb1_ptr: *const u8,
    cr0_ptr: *const u8,
    cr1_ptr: *const u8,
    o0_ptr: *mut f32,
    o1_ptr: *mut f32,
    o2_ptr: *mut f32,
    s0_ptr: *mut f32,
    s1_ptr: *mut f32,
    s2_ptr: *mut f32,
    next_row_ptr: *mut [f32; 3],
    cw: usize,
    absorb: f32,
) -> usize {
    unsafe {
        let mut tile = AlignedTile([0.0f32; 3 * TILE_BLOCKS * 8]);
        let mut cx = 1usize;
        while cx + 7 <= cw {
            let blocks = ((cw - cx - 3) / 4).min(TILE_BLOCKS);
            let tile_px = blocks * 8;
            let x = cx << 1;
            // Stage 1: YUV420 -> planar sRGB [0, 1] into L1 tile.
            {
                let base = tile.0.as_mut_ptr();
                yuv_to_srgb_tile(
                    y_ptr.add(x),
                    cb0_ptr.add(cx - 1),
                    cb1_ptr.add(cx - 1),
                    cr0_ptr.add(cx - 1),
                    cr1_ptr.add(cx - 1),
                    base,
                    base.add(tile_px),
                    base.add(2 * tile_px),
                    blocks,
                );
            }

            // Stage 2: In-place 2x4 unrolled NEON sRGB EOTF (zero register spills).
            srgb_eotf_neon(&mut tile.0[..3 * tile_px]);

            // Stage 3: LinearRGB -> Scale-1 downscale + positive planar XYB.
            // Re-derive raw pointers after the `&mut` slice borrow for strict provenance.
            let base_in = tile.0.as_ptr();
            let (s0_off, s1_off, s2_off) = if DS == DS_STORE_EVEN || DS == DS_FINISH_ODD {
                (s0_ptr.add(cx), s1_ptr.add(cx), s2_ptr.add(cx))
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
            };
            let next_off = if DS == DS_FINISH_ODD || DS == DS_DUP_EVEN {
                next_row_ptr.add(cx)
            } else {
                std::ptr::null_mut()
            };
            lin_to_xyb_and_downscale_tile::<DS>(
                base_in,
                base_in.add(tile_px),
                base_in.add(2 * tile_px),
                o0_ptr.add(x),
                o1_ptr.add(x),
                o2_ptr.add(x),
                s0_off,
                s1_off,
                s2_off,
                next_off,
                blocks,
                absorb,
            );

            cx += blocks * 4;
        }
        cx
    }
}
