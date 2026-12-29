//! Optional Apple Metal GPU hybrid accelerator for multi-scale motion estimation.
//!
//! Gracefully falls back to CPU when running on non-macOS targets, when Metal is
//! unavailable (e.g. headless/restricted environments), or when `R495_METAL=off`.

use super::motion::Vector;

/// Precomputed quarter-pel motion vectors for a single 32x32, 16x16, or 8x8 block.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct GpuBlockMv {
    pub uni0: [i16; 2],
    pub uni1: [i16; 2],
    pub comp0: [i16; 2],
    pub comp1: [i16; 2],
}

impl GpuBlockMv {
    #[inline]
    pub fn uni(self, list: usize) -> Vector {
        let [x, y] = if list == 0 { self.uni0 } else { self.uni1 };
        Vector { x, y }
    }

    #[inline]
    pub fn comp(self) -> [Vector; 2] {
        [
            Vector { x: self.comp0[0], y: self.comp0[1] },
            Vector { x: self.comp1[0], y: self.comp1[1] },
        ]
    }
}

/// Full-frame multi-scale GPU motion field (32x32, 16x16, 8x8) computed in one Metal dispatch.
pub(super) struct GpuMotionField {
    cols32: usize,
    rows32: usize,
    cols16: usize,
    rows16: usize,
    cols8: usize,
    rows8: usize,
    mvs32: Vec<GpuBlockMv>,
    mvs16: Vec<GpuBlockMv>,
    mvs8: Vec<GpuBlockMv>,
}

impl GpuMotionField {
    #[inline]
    pub fn at(&self, x: usize, y: usize, side: usize) -> Option<GpuBlockMv> {
        match side {
            32 => {
                let cx = x / 32;
                let cy = y / 32;
                (cx < self.cols32 && cy < self.rows32)
                    .then(|| self.mvs32[cy * self.cols32 + cx])
            }
            16 => {
                let cx = x / 16;
                let cy = y / 16;
                (cx < self.cols16 && cy < self.rows16)
                    .then(|| self.mvs16[cy * self.cols16 + cx])
            }
            8 => {
                let cx = x / 8;
                let cy = y / 8;
                (cx < self.cols8 && cy < self.rows8)
                    .then(|| self.mvs8[cy * self.cols8 + cx])
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MetalMeMode {
    Off,
    /// Offload async perceptual SSIMULACRA2 scoring to Metal GPU (zero WPP stall, lower peak RAM).
    SsimOnly,
    /// Offload both multi-scale ME (compact CPU polish + finalist pruning) and SSIMULACRA2 to Metal GPU.
    ReplaceSearch,
    /// Use GPU MVs strictly as additional seeds alongside full CPU search + GPU SSIMULACRA2.
    SeedOnly,
}

impl MetalMeMode {
    #[inline]
    pub(super) fn uses_me(self) -> bool {
        matches!(self, Self::ReplaceSearch | Self::SeedOnly)
    }

    #[inline]
    pub(super) fn uses_ssim2(self) -> bool {
        !matches!(self, Self::Off)
    }
}

pub(super) fn metal_me_mode() -> MetalMeMode {
    crate::scoped_once!(MetalMeMode, || {
        match crate::preset::tuning_var("R495_METAL").as_deref() {
            Ok("off") | Ok("0") => MetalMeMode::Off,
            Ok("auto") | Ok("ssim") => MetalMeMode::SsimOnly,
            Ok("seed") => MetalMeMode::SeedOnly,
            Ok("full") | Ok("1") | Ok("on") | Ok("replace") => MetalMeMode::ReplaceSearch,
            _ => MetalMeMode::Off,
        }
    })
}

#[cfg(target_os = "macos")]
const METAL_ME_MSL: &str = concat!(include_str!("metal_me.metal"), "\0");
#[cfg(target_os = "macos")]
const METAL_SSIM2_MSL: &str = concat!(include_str!("metal_ssim2.metal"), "\0");

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn tinymedia_metal_init(
        msl_src: *const std::ffi::c_char,
        ssim2_msl_src: *const std::ffi::c_char,
    ) -> i32;
    fn tinymedia_metal_estimate_bi(
        src: *const u8,
        src_w: u32,
        src_h: u32,
        padded_w: u32,
        padded_h: u32,
        ref0: *const u8,
        ref1: *const u8,
        b_weight: i32,
        radius_px: i32,
        out32: *mut i16,
        out16: *mut i16,
        out8: *mut i16,
    ) -> i32;
    fn tinymedia_metal_estimate_uni(
        src: *const u8,
        src_w: u32,
        src_h: u32,
        padded_w: u32,
        padded_h: u32,
        ref0: *const u8,
        radius_px: i32,
        out32: *mut i16,
        out16: *mut i16,
        out8: *mut i16,
    ) -> i32;
    fn tinymedia_metal_ssimulacra2_yuv420(
        src_y: *const u8,
        src_cb: *const u8,
        src_cr: *const u8,
        src_y_stride: u32,
        src_c_stride: u32,
        rec_y: *const u8,
        rec_cb: *const u8,
        rec_cr: *const u8,
        rec_y_stride: u32,
        rec_c_stride: u32,
        w0: u32,
        h0: u32,
        total_scales: u32,
        needs: *const u8,
        gauss9: *const f32,
        absorb: f32,
        out_ssim: *mut f64,
        out_edge: *mut f64,
    ) -> i32;
}

pub(super) fn is_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        static READY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *READY.get_or_init(|| unsafe {
            tinymedia_metal_init(
                METAL_ME_MSL.as_ptr().cast::<std::ffi::c_char>(),
                METAL_SSIM2_MSL.as_ptr().cast::<std::ffi::c_char>(),
            ) != 0
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Evaluate all SSIMULACRA2 scales on Metal GPU. Returns `Some((avg_ssim, avg_edge))` per scale.
#[allow(clippy::too_many_arguments)]
pub(super) fn ssimulacra2_yuv420_scales(
    src: super::score::Yuv420Frame<'_>,
    rec: super::score::Yuv420Frame<'_>,
    total_scales: usize,
    needs: &[u8; 18],
    gauss9: &[f32; 9],
    absorb: f32,
) -> Option<([[f64; 6]; 6], [[f64; 12]; 6])> {
    #[cfg(target_os = "macos")]
    {
        if total_scales == 0 || total_scales > 6 || !is_available() {
            return None;
        }
        let mut out_ssim = [[0.0f64; 6]; 6];
        let mut out_edge = [[0.0f64; 12]; 6];
        let ok = unsafe {
            tinymedia_metal_ssimulacra2_yuv420(
                src.planes[0].as_ptr(),
                src.planes[1].as_ptr(),
                src.planes[2].as_ptr(),
                src.y_stride as u32,
                src.c_stride as u32,
                rec.planes[0].as_ptr(),
                rec.planes[1].as_ptr(),
                rec.planes[2].as_ptr(),
                rec.y_stride as u32,
                rec.c_stride as u32,
                src.width as u32,
                src.height as u32,
                total_scales as u32,
                needs.as_ptr(),
                gauss9.as_ptr(),
                absorb,
                out_ssim.as_mut_ptr().cast::<f64>(),
                out_edge.as_mut_ptr().cast::<f64>(),
            )
        };
        if ok != 0 {
            Some((out_ssim, out_edge))
        } else {
            None
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (src, rec, total_scales, needs, gauss9, absorb);
        None
    }
}

pub(super) fn estimate_bi(
    src: &[u8],
    [src_w, src_h]: [usize; 2],
    [padded_w, padded_h]: [usize; 2],
    ref0: &[u8],
    ref1: &[u8],
    b_weight: i32,
    radius_px: i32,
) -> Option<GpuMotionField> {
    #[cfg(target_os = "macos")]
    {
        if src.len() < src_w * src_h || ref0.len() < padded_w * padded_h || ref1.len() < padded_w * padded_h {
            return None;
        }
        if !is_available() {
            return None;
        }
        let cols32 = padded_w.div_ceil(32);
        let rows32 = padded_h.div_ceil(32);
        let cols16 = padded_w.div_ceil(16);
        let rows16 = padded_h.div_ceil(16);
        let cols8 = padded_w.div_ceil(8);
        let rows8 = padded_h.div_ceil(8);
        let mut mvs32 = vec![GpuBlockMv::default(); cols32 * rows32];
        let mut mvs16 = vec![GpuBlockMv::default(); cols16 * rows16];
        let mut mvs8 = vec![GpuBlockMv::default(); cols8 * rows8];
        let ok = unsafe {
            tinymedia_metal_estimate_bi(
                src.as_ptr(),
                src_w as u32,
                src_h as u32,
                padded_w as u32,
                padded_h as u32,
                ref0.as_ptr(),
                ref1.as_ptr(),
                b_weight,
                radius_px,
                mvs32.as_mut_ptr().cast::<i16>(),
                mvs16.as_mut_ptr().cast::<i16>(),
                mvs8.as_mut_ptr().cast::<i16>(),
            )
        };
        if ok != 0 {
            Some(GpuMotionField {
                cols32,
                rows32,
                cols16,
                rows16,
                cols8,
                rows8,
                mvs32,
                mvs16,
                mvs8,
            })
        } else {
            None
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (src, src_w, src_h, padded_w, padded_h, ref0, ref1, b_weight, radius_px);
        None
    }
}

pub(super) fn estimate_uni(
    src: &[u8],
    [src_w, src_h]: [usize; 2],
    [padded_w, padded_h]: [usize; 2],
    ref0: &[u8],
    radius_px: i32,
) -> Option<GpuMotionField> {
    #[cfg(target_os = "macos")]
    {
        if src.len() < src_w * src_h || ref0.len() < padded_w * padded_h {
            return None;
        }
        if !is_available() {
            return None;
        }
        let cols32 = padded_w.div_ceil(32);
        let rows32 = padded_h.div_ceil(32);
        let cols16 = padded_w.div_ceil(16);
        let rows16 = padded_h.div_ceil(16);
        let cols8 = padded_w.div_ceil(8);
        let rows8 = padded_h.div_ceil(8);
        let mut mvs32 = vec![GpuBlockMv::default(); cols32 * rows32];
        let mut mvs16 = vec![GpuBlockMv::default(); cols16 * rows16];
        let mut mvs8 = vec![GpuBlockMv::default(); cols8 * rows8];
        let ok = unsafe {
            tinymedia_metal_estimate_uni(
                src.as_ptr(),
                src_w as u32,
                src_h as u32,
                padded_w as u32,
                padded_h as u32,
                ref0.as_ptr(),
                radius_px,
                mvs32.as_mut_ptr().cast::<i16>(),
                mvs16.as_mut_ptr().cast::<i16>(),
                mvs8.as_mut_ptr().cast::<i16>(),
            )
        };
        if ok != 0 {
            Some(GpuMotionField {
                cols32,
                rows32,
                cols16,
                rows16,
                cols8,
                rows8,
                mvs32,
                mvs16,
                mvs8,
            })
        } else {
            None
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (src, src_w, src_h, padded_w, padded_h, ref0, radius_px);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_me_recovers_known_shift_when_available() {
        if !is_available() {
            return;
        }
        for &(w, h) in &[(1280usize, 720usize), (1920, 1080)] {
            let pw = w.next_multiple_of(32);
            let ph = h.next_multiple_of(32);
            let mut ref0 = vec![0u8; pw * ph];
            let mut ref1 = vec![0u8; pw * ph];
            let mut src = vec![0u8; w * h];
            for y in 0..ph {
                for x in 0..pw {
                    let fx = x as f32;
                    let fy = y as f32;
                    let v = 128.0
                        + 50.0 * (fx * 0.045 + fy * 0.025).sin()
                        + 35.0 * (fx * 0.017 - fy * 0.061).cos()
                        + 25.0 * ((fx * 0.11).sin() * (fy * 0.09).cos());
                    let b = v.round().clamp(16.0, 235.0) as u8;
                    ref0[y * pw + x] = b;
                    ref1[y * pw + x] = b;
                }
            }
            // Shift src by (+6, -4) integer pixels relative to ref0/ref1.
            for y in 0..h {
                for x in 0..w {
                    let rx = (x as isize + 6).clamp(0, (pw - 1) as isize) as usize;
                    let ry = (y as isize - 4).clamp(0, (ph - 1) as isize) as usize;
                    src[y * w + x] = ref0[ry * pw + rx];
                }
            }
            let _ = estimate_bi(&src, [w, h], [pw, ph], &ref0, &ref1, 8, 48).unwrap();
            let t0 = std::time::Instant::now();
            let iters = 10;
            let mut field = estimate_bi(&src, [w, h], [pw, ph], &ref0, &ref1, 8, 48).unwrap();
            for _ in 1..iters {
                field = estimate_bi(&src, [w, h], [pw, ph], &ref0, &ref1, 8, 48).unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
            let mv = field.at(w / 2, h / 2, 16).unwrap();
            eprintln!("Metal ME {w}x{h}: {ms:.2} ms/frame (avg of {iters}), center 16x16 uni0={:?} comp={:?}", mv.uni0, mv.comp());
            assert!(
                (mv.uni0[0] - 24).abs() <= 1 && (mv.uni0[1] + 16).abs() <= 1,
                "expected (+6, -4)px = (+24, -16) qpel within 1 qpel, got {:?}",
                mv.uni0
            );
        }
    }
}
