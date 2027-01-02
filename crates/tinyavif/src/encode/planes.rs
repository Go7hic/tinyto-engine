use super::*;

#[derive(Clone, Copy)]
pub(super) struct Picture<'a> {
    pub(super) rgba: &'a [u8],
    pub(super) stride: usize,
    pub(super) x0: usize,
    pub(super) y0: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) alpha_only: bool,
}

impl<'a> Picture<'a> {
    pub(super) fn new(rgba: &'a [u8], width: u32, height: u32) -> Result<Self, EncodeError> {
        let pic = Self::new_rgba(rgba, width, height)?;
        if pic.has_transparency() {
            return Err(EncodeError::Transparency);
        }
        Ok(pic)
    }

    pub(super) fn new_rgba(rgba: &'a [u8], width: u32, height: u32) -> Result<Self, EncodeError> {
        let width = width as usize;
        let height = height as usize;
        if !(1..=MAX_FRAME_SIDE).contains(&width) || !(1..=MAX_FRAME_SIDE).contains(&height) {
            return Err(EncodeError::Dimensions);
        }
        let expected = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(EncodeError::Dimensions)?;
        if rgba.len() != expected {
            return Err(EncodeError::SampleCount);
        }
        Ok(Self {
            rgba,
            stride: width,
            x0: 0,
            y0: 0,
            width,
            height,
            alpha_only: false,
        })
    }

    pub(super) fn has_transparency(self) -> bool {
        self.rgba.chunks_exact(4).any(|pixel| pixel[3] != 255)
    }

    pub(super) fn as_alpha(self) -> Self {
        Self {
            alpha_only: true,
            ..self
        }
    }

    pub(super) fn tile(self, x0: usize, y0: usize, width: usize, height: usize) -> Self {
        Self {
            x0: self.x0 + x0,
            y0: self.y0 + y0,
            width,
            height,
            ..self
        }
    }

    pub(super) fn gbr(self, x: usize, y: usize) -> [u8; 3] {
        let x = self.x0 + x.min(self.width - 1);
        let y = self.y0 + y.min(self.height - 1);
        let at = (y * self.stride + x) * 4;
        if self.alpha_only {
            let a = self.rgba[at + 3];
            [a, 128, 128]
        } else {
            [self.rgba[at + 1], self.rgba[at + 2], self.rgba[at]]
        }
    }

    pub(super) fn yuv(self, x: usize, y: usize) -> [i32; 3] {
        rgb_to_yuv(self.gbr(x, y))
    }

    pub(super) fn dc4<const C: usize>(
        self,
        x: usize,
        y: usize,
        plane: &impl Fn([u8; 3]) -> [u8; C],
    ) -> [u8; C] {
        let samples = 4 * (usize::from(y > 0) + usize::from(x > 0));
        if samples == 0 {
            return [128; C];
        }
        let mut sum = [0usize; C];
        for i in 0..4 {
            if y > 0 {
                let values = plane(self.gbr(x + i, y - 1));
                for (total, value) in sum.iter_mut().zip(values) {
                    *total += usize::from(value);
                }
            }
            if x > 0 {
                let values = plane(self.gbr(x - 1, y + i));
                for (total, value) in sum.iter_mut().zip(values) {
                    *total += usize::from(value);
                }
            }
        }
        sum.map(|total| ((total + samples / 2) / samples) as u8)
    }
}

pub(super) fn rgb_to_yuv(gbr: [u8; 3]) -> [i32; 3] {
    let [g, b, r] = gbr.map(i32::from);
    let y = (3483 * r + 11718 * g + 1183 * b + 8192) >> 14;
    let u = ((-1877 * r - 6315 * g + 8192 * b + 8192) >> 14) + 128;
    let v = ((8192 * r - 7441 * g - 751 * b + 8192) >> 14) + 128;
    [y, u.min(255), v.min(255)]
}

/// Contiguous green (or alpha) plane padded by 1 sample on right and bottom
/// so curvature/variance kernels read neighbors without per-pixel clamping.
pub(crate) struct GreenPlane {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) stride: usize,
    pub(crate) data: Vec<u8>,
}

/// Pre-converted contiguous planar Y/U/V + Green source planes for a tile.
pub(crate) struct SourcePlanes {
    pub(crate) coded_width: usize,
    pub(crate) mono: bool,
    pub(crate) y: Vec<i16>,
    pub(crate) u: Vec<i16>,
    pub(crate) v: Vec<i16>,
    pub(crate) green: GreenPlane,
}

impl SourcePlanes {
    pub(super) fn new(picture: Picture<'_>, coded_width: usize, coded_height: usize, format: ColorFormat) -> Self {
        let width = picture.width;
        let height = picture.height;
        let green_stride = width + 1;
        let mut green_data = vec![0u8; green_stride * (height + 1)];
        let mono = format.monochrome();
        let mut y_plane = vec![0i16; coded_width * coded_height];
        let (mut u_plane, mut v_plane) = if mono {
            (Vec::new(), Vec::new())
        } else {
            (
                vec![0i16; coded_width * coded_height],
                vec![0i16; coded_width * coded_height],
            )
        };

        const DIVISOR_10: u32 = 85 * 16384;
        const SHIFT_10: u32 = 32 + DIVISOR_10.ilog2();
        const MUL_10: u64 = ((1u64 << SHIFT_10) + DIVISOR_10 as u64 - 1) / DIVISOR_10 as u64;

        let convert_ten = |r: i32, g: i32, b: i32, coeffs: &[[i32; 3]; 3]| -> [i16; 3] {
            const DIV_I: i32 = DIVISOR_10 as i32;
            let eval = |plane: usize| -> i16 {
                let [kr, kg, kb] = coeffs[plane];
                let raw = kr * r + kg * g + kb * b;
                let offset = if plane == 0 { 0 } else { 512 };
                let num = raw * 341 + DIV_I * offset + DIV_I / 2;
                let q = ((u64::from(num as u32) * MUL_10) >> SHIFT_10) as i32;
                q.clamp(0, 1023) as i16
            };
            [eval(0), eval(1), eval(2)]
        };

        let pic_stride = picture.stride;
        let x0 = picture.x0;
        let y0 = picture.y0;
        let rgba = picture.rgba;
        let alpha_only = picture.alpha_only;

        if mono {
            let fill_mono_row = |(row_idx, (g_row, y_row)): (usize, (&mut [u8], &mut [i16]))| {
                let src_base = ((y0 + row_idx) * pic_stride + x0) * 4;
                let chan = if alpha_only { 3 } else { 1 };
                for x in 0..width {
                    let s = rgba[src_base + x * 4 + chan];
                    g_row[x] = s;
                    y_row[x] = i16::from(s);
                }
                let last = g_row[width - 1];
                g_row[width] = last;
                y_row[width..].fill(i16::from(last));
            };
            #[cfg(not(target_arch = "wasm32"))]
            if height >= 64 {
                green_data[..height * green_stride]
                    .par_chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_mono_row);
            } else {
                green_data[..height * green_stride]
                    .chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_mono_row);
            }
            #[cfg(target_arch = "wasm32")]
            green_data[..height * green_stride]
                .chunks_exact_mut(green_stride)
                .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .enumerate()
                .for_each(fill_mono_row);
        } else {
            const COEFFS_601: [[i32; 3]; 3] = [
                [4899, 9617, 1868],
                [-2765, -5427, 8192],
                [8192, -6860, -1332],
            ];
            const COEFFS_709: [[i32; 3]; 3] = [
                [3483, 11718, 1183],
                [-1877, -6315, 8192],
                [8192, -7441, -751],
            ];
            let fill_color_row = |(row_idx, (((g_row, y_row), u_row), v_row)): (
                usize,
                (((&mut [u8], &mut [i16]), &mut [i16]), &mut [i16]),
            )| {
                let src_base = ((y0 + row_idx) * pic_stride + x0) * 4;
                let src_row = &rgba[src_base..src_base + width * 4];
                match format {
                    ColorFormat::Bt601Ten => {
                        for (x, px) in src_row.chunks_exact(4).enumerate() {
                            g_row[x] = px[1];
                            let [yv, uv, vv] = convert_ten(
                                i32::from(px[0]),
                                i32::from(px[1]),
                                i32::from(px[2]),
                                &COEFFS_601,
                            );
                            y_row[x] = yv;
                            u_row[x] = uv;
                            v_row[x] = vv;
                        }
                    }
                    ColorFormat::Bt709Ten => {
                        for (x, px) in src_row.chunks_exact(4).enumerate() {
                            g_row[x] = px[1];
                            let [yv, uv, vv] = convert_ten(
                                i32::from(px[0]),
                                i32::from(px[1]),
                                i32::from(px[2]),
                                &COEFFS_709,
                            );
                            y_row[x] = yv;
                            u_row[x] = uv;
                            v_row[x] = vv;
                        }
                    }
                    _ => {
                        for (x, px) in src_row.chunks_exact(4).enumerate() {
                            let r = i32::from(px[0]);
                            let g = i32::from(px[1]);
                            let b = i32::from(px[2]);
                            g_row[x] = px[1];
                            y_row[x] = ((3483 * r + 11718 * g + 1183 * b + 8192) >> 14) as i16;
                            u_row[x] =
                                ((((-1877 * r - 6315 * g + 8192 * b + 8192) >> 14) + 128).min(255))
                                    as i16;
                            v_row[x] =
                                ((((8192 * r - 7441 * g - 751 * b + 8192) >> 14) + 128).min(255))
                                    as i16;
                        }
                    }
                }
                g_row[width] = g_row[width - 1];
                let ly = y_row[width - 1];
                let lu = u_row[width - 1];
                let lv = v_row[width - 1];
                y_row[width..].fill(ly);
                u_row[width..].fill(lu);
                v_row[width..].fill(lv);
            };
            #[cfg(not(target_arch = "wasm32"))]
            if height >= 64 {
                green_data[..height * green_stride]
                    .par_chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .zip(u_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .zip(v_plane[..height * coded_width].par_chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_color_row);
            } else {
                green_data[..height * green_stride]
                    .chunks_exact_mut(green_stride)
                    .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .zip(u_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .zip(v_plane[..height * coded_width].chunks_exact_mut(coded_width))
                    .enumerate()
                    .for_each(fill_color_row);
            }
            #[cfg(target_arch = "wasm32")]
            green_data[..height * green_stride]
                .chunks_exact_mut(green_stride)
                .zip(y_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .zip(u_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .zip(v_plane[..height * coded_width].chunks_exact_mut(coded_width))
                .enumerate()
                .for_each(fill_color_row);
        }

        // Pad the extra bottom row of green_data and any bottom padding rows of Y/U/V.
        let last_g = (height - 1) * green_stride;
        green_data.copy_within(last_g..last_g + green_stride, height * green_stride);
        if height < coded_height {
            let last_y = (height - 1) * coded_width;
            for r in height..coded_height {
                y_plane.copy_within(last_y..last_y + coded_width, r * coded_width);
                if !mono {
                    u_plane.copy_within(last_y..last_y + coded_width, r * coded_width);
                    v_plane.copy_within(last_y..last_y + coded_width, r * coded_width);
                }
            }
        }

        Self {
            coded_width,
            mono,
            y: y_plane,
            u: u_plane,
            v: v_plane,
            green: GreenPlane {
                width,
                height,
                stride: green_stride,
                data: green_data,
            },
        }
    }
}

