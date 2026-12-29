//! Shared SSIMULACRA2 arithmetic used by the engine and application adapters.
//!
//! Moved from Tinyto's existing image ruler. The attributed metric portions retain their
//! BSD-2-Clause and MIT notices in THIRD_PARTY_NOTICES.md.

/// SSIMULACRA2 against one fixed picture: the `ssimulacra2` crate's computation (0.5.1). Every step
/// is the crate's own, in the same order and with the same types, so a comparison returns exactly
/// what `ssimulacra2::compute_frame_ssimulacra2` does for the same pair: its colour conversions
/// pixel by pixel (`positive_xyb`), its halving of the scales (`downscale_by_2`), its blur
/// (`gaussian`) row by row and column by column, and its sums in the order it adds them.
///
/// Of the reference it keeps the positive XYB planes of each scale, 12 bytes a pixel at full size
/// and a third more below. A comparison filters the reference's means and squares again beside
/// the candidate's, a tile at a time (`ScaleGrid`), and holds a few dozen rows of each plane where
/// it works: keeping the reference's nine planes a scale took 48 bytes a pixel, and a comparison
/// that built its planes whole 76 to 88 more. A search's
/// reference on a small picture keeps the blurred means and squares as well (`for_search`).
pub struct Ssimulacra2Reference {
    width: usize,
    height: usize,
    /// The reference at each scale.
    scales: Vec<ReferenceScale>,
}

/// The reference at one scale: its positive XYB planes and, when it keeps them, their blurred
/// means and blurred squares (`[means, squares]`, a plane a channel each).
struct ReferenceScale {
    planes: [Vec<f32>; 3],
    blurred: Option<[[Vec<f32>; 3]; 2]>,
}

const NUM_SCALES: usize = 6;

/// The most pixels a search's reference keeps its blurred means and squares for
/// (`Ssimulacra2Reference::for_search`), 32 bytes a pixel, at most 128 MB, and works a
/// comparison's six scales out together (the smaller scales in linear light and every scale's
/// tiles held at once, about 10 bytes a pixel more). A comparison then filters three planes a
/// channel instead of five, and its threads stay busy where a small picture's scales are too
/// narrow for one scale's tiles to keep them so: on such a picture a search costs no more CPU or
/// time than when the reference kept all its planes. On a larger picture the full scale goes
/// first, alone, and its tiles keep every thread busy.
const SEARCH_BLURS_PIXELS: usize = 4_000_000;

impl Ssimulacra2Reference {
    pub(crate) fn retained_bytes(&self) -> u64 {
        let mut bytes = std::mem::size_of::<Self>()
            + self.scales.capacity() * std::mem::size_of::<ReferenceScale>();
        for scale in &self.scales {
            for plane in &scale.planes {
                bytes += plane.capacity() * std::mem::size_of::<f32>();
            }
            if let Some(blurred) = &scale.blurred {
                for planes in blurred {
                    for plane in planes {
                        bytes += plane.capacity() * std::mem::size_of::<f32>();
                    }
                }
            }
        }
        bytes as u64
    }

    /// `rgb` is packed 8-bit sRGB, `width` x `height`, at least 8x8.
    pub fn new(rgb: &[u8], width: usize, height: usize) -> Self {
        Self::of(Bitmap::packed(rgb, width, height))
    }

    /// The reference of `bitmap`, at least 8x8: its XYB planes alone.
    pub fn of(bitmap: Bitmap) -> Self {
        Self::made(bitmap, false)
    }

    /// The reference of `bitmap` that a search compares many candidates against: on a picture
    /// of at most SEARCH_BLURS_PIXELS it keeps the blurred means and squares too, and works a
    /// comparison's scales out together.
    pub fn for_search(bitmap: Bitmap) -> Self {
        Self::made(bitmap, bitmap.width * bitmap.height <= SEARCH_BLURS_PIXELS)
    }

    /// The reference of `bitmap`, with the blurred means and squares when `keep_blurred`.
    pub fn made(bitmap: Bitmap, keep_blurred: bool) -> Self {
        let mut scales = Vec::with_capacity(NUM_SCALES);
        for_each_scale(
            bitmap,
            |_, scale| {
                let planes = scale.xyb_planes();
                let (width, height) = scale.size();
                let blurred = keep_blurred.then(|| {
                    [false, true].map(|square| {
                        std::array::from_fn(|c| blur_whole(&planes[c], width, height, square))
                    })
                });
                scales.push(ReferenceScale { planes, blurred });
            },
            drop,
        );
        Self {
            width: bitmap.width,
            height: bitmap.height,
            scales,
        }
    }

    /// SSIMULACRA2 of `rgb` (packed 8-bit sRGB of the reference's size) against the reference.
    pub fn compare(&self, rgb: &[u8]) -> f64 {
        self.compare_bitmap(Bitmap::packed(rgb, self.width, self.height))
    }

    /// SSIMULACRA2 of `bitmap`, of the reference's size, against the reference.
    pub fn compare_bitmap(&self, bitmap: Bitmap) -> f64 {
        let together = self.scales[0].blurred.is_some();
        self.compare_scales(bitmap, together)
    }

    /// `compare_bitmap`, its six scales worked out `together` or the full scale first.
    pub fn compare_scales(&self, bitmap: Bitmap, together: bool) -> f64 {
        debug_assert_eq!((bitmap.width, bitmap.height), (self.width, self.height));
        let mut scores = Vec::with_capacity(self.scales.len());
        let mut scales = vec![LinearScale::Full(bitmap)];
        if !together {
            scores.extend(scale_scores(&self.scales[..1], &scales));
        }
        // The candidate at each smaller scale the reference has, halved in linear light from the
        // scale above as the crate halves it.
        while scales.len() < self.scales.len() {
            let next = scales[scales.len() - 1].halved();
            scales.push(LinearScale::Halved(next));
        }
        let done = scores.len();
        scores.extend(scale_scores(&self.scales[done..], &scales[done..]));
        weighted_score(&scores)
    }
}

/// A picture of 8-bit sRGB samples as the ruler draws it: `channels` samples a pixel with red,
/// green and blue first (3, packed RGB; 4, an RGBA bitmap drawn over an opaque background, whose
/// alpha is not read), its rows `row_stride` bytes apart.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Bitmap<'a> {
    pub samples: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub row_stride: usize,
}

impl<'a> Bitmap<'a> {
    /// Packed RGB, `width` x `height`.
    pub fn packed(rgb: &'a [u8], width: usize, height: usize) -> Self {
        Self {
            samples: rgb,
            width,
            height,
            channels: 3,
            row_stride: width * 3,
        }
    }

    /// An RGBA bitmap, `width` x `height`, as `render::Picture::draw_rgba` draws one.
    pub fn rgba(rgba: &'a [u8], width: usize, height: usize) -> Self {
        Self {
            samples: rgba,
            width,
            height,
            channels: 4,
            row_stride: width * 4,
        }
    }

    /// Row `y` in linear light, as the crate converts 8-bit sRGB (`srgb_to_linear`).
    fn linear_row(&self, y: usize, out: &mut [[f32; 3]]) {
        self.linear_span(y, 0..self.width, out);
    }

    /// The samples `span` of row `y` in linear light.
    fn linear_span(&self, y: usize, span: std::ops::Range<usize>, out: &mut [[f32; 3]]) {
        let table = srgb_to_linear();
        let row = &self.samples[y * self.row_stride + span.start * self.channels..]
            [..span.len() * self.channels];
        for (pixel, out) in row.chunks_exact(self.channels).zip(out.iter_mut()) {
            *out = [
                table[usize::from(pixel[0])],
                table[usize::from(pixel[1])],
                table[usize::from(pixel[2])],
            ];
        }
    }
}

/// A picture in linear light at one of SSIMULACRA2's scales: at full size its bitmap, converted
/// row by row as it is read; below, halved from the scale above as the crate halves it.
enum LinearScale<'a> {
    Full(Bitmap<'a>),
    Halved(ssimulacra2::LinearRgb),
}

impl LinearScale<'_> {
    fn size(&self) -> (usize, usize) {
        match self {
            Self::Full(bitmap) => (bitmap.width, bitmap.height),
            Self::Halved(linear) => (linear.width(), linear.height()),
        }
    }

    /// The samples `span` of row `y` as positive XYB, into `out`, one row of each plane; `scratch`
    /// takes them in linear light.
    fn xyb_span(
        &self,
        y: usize,
        span: std::ops::Range<usize>,
        scratch: &mut Vec<[f32; 3]>,
        out: [&mut [f32]; 3],
    ) {
        let width = self.size().0;
        let row: &[[f32; 3]] = match self {
            Self::Full(bitmap) => {
                scratch.resize(span.len(), [0.0; 3]);
                bitmap.linear_span(y, span, scratch);
                scratch
            }
            Self::Halved(linear) => &linear.data()[y * width + span.start..][..span.len()],
        };
        let [plane_x, plane_y, plane_b] = out;
        for (((pixel, x), y), b) in row
            .iter()
            .zip(plane_x.iter_mut())
            .zip(plane_y.iter_mut())
            .zip(plane_b.iter_mut())
        {
            [*x, *y, *b] = positive_xyb(pixel);
        }
    }

    /// The picture's positive XYB planes, whole.
    fn xyb_planes(&self) -> [Vec<f32>; 3] {
        use rayon::prelude::*;
        const BAND_ROWS: usize = 16;
        let bitmap = match self {
            Self::Full(bitmap) => bitmap,
            Self::Halved(linear) => return positive_xyb_planes(linear),
        };
        let (width, height) = (bitmap.width, bitmap.height);
        let band = width * BAND_ROWS;
        let mut planes = [
            vec![0f32; width * height],
            vec![0f32; width * height],
            vec![0f32; width * height],
        ];
        let [plane_x, plane_y, plane_b] = &mut planes;
        plane_x
            .par_chunks_mut(band)
            .zip(plane_y.par_chunks_mut(band))
            .zip(plane_b.par_chunks_mut(band))
            .enumerate()
            .for_each_init(Vec::new, |scratch, (index, ((x, y), b))| {
                for (row, ((x, y), b)) in x
                    .chunks_exact_mut(width)
                    .zip(y.chunks_exact_mut(width))
                    .zip(b.chunks_exact_mut(width))
                    .enumerate()
                {
                    self.xyb_span(index * BAND_ROWS + row, 0..width, scratch, [x, y, b]);
                }
            });
        planes
    }

    /// The next scale: this one halved in linear light.
    fn halved(&self) -> ssimulacra2::LinearRgb {
        match self {
            Self::Full(bitmap) => halve_bitmap(bitmap),
            Self::Halved(linear) => downscale_by_2(linear),
        }
    }
}

/// The crate's scale loop: the picture at each of up to six scales, halved in linear light, to
/// `visit`, and each scale then to `keep` once the next is made from it. Like the crate, the size
/// check reads the previous scale's size, so the last scale may be smaller than 8 pixels.
fn for_each_scale<'a>(
    bitmap: Bitmap<'a>,
    mut visit: impl FnMut(usize, &LinearScale<'a>),
    mut keep: impl FnMut(LinearScale<'a>),
) {
    let (mut width, mut height) = (bitmap.width, bitmap.height);
    let mut scale = LinearScale::Full(bitmap);
    for index in 0..NUM_SCALES {
        if width < 8 || height < 8 {
            break;
        }
        if index > 0 {
            let next = LinearScale::Halved(scale.halved());
            keep(std::mem::replace(&mut scale, next));
            (width, height) = scale.size();
        }
        visit(index, &scale);
    }
    keep(scale);
}

/// The crate's `Xyb::from(linear.clone())`, `make_positive_xyb` and `xyb_to_planar`, a band of
/// rows at a time in parallel, each band written straight into its rows of the planes: every step
/// works on one pixel alone (`positive_xyb`), so the planes are the same.
pub fn positive_xyb_planes(linear: &ssimulacra2::LinearRgb) -> [Vec<f32>; 3] {
    use rayon::prelude::*;
    const BAND_ROWS: usize = 64;
    let width = linear.width();
    let band = width * BAND_ROWS;
    let pixels = linear.data().len();
    let mut planes = [vec![0f32; pixels], vec![0f32; pixels], vec![0f32; pixels]];
    let [plane_x, plane_y, plane_b] = &mut planes;
    linear
        .data()
        .par_chunks(band)
        .zip(plane_x.par_chunks_mut(band))
        .zip(plane_y.par_chunks_mut(band))
        .zip(plane_b.par_chunks_mut(band))
        .for_each(|(((rows, plane_x), plane_y), plane_b)| {
            for (((pixel, x), y), b) in rows
                .iter()
                .zip(plane_x.iter_mut())
                .zip(plane_y.iter_mut())
                .zip(plane_b.iter_mut())
            {
                [*x, *y, *b] = positive_xyb(pixel);
            }
        });
    planes
}

/// One linear pixel as yuvxyb's `linear_rgb_to_xyb` (0.4.2, MIT, Copyright (c) the rust-av
/// developers) converts it with its default `fastmath` cube root, and then as the crate's
/// `make_positive_xyb` shifts it, operation for operation. The crate calls the cube root for each
/// sample out of line; here it is inlined, so that a band of pixels is converted in vector lanes.
#[inline(always)]
fn positive_xyb(rgb: &[f32; 3]) -> [f32; 3] {
    const K_M02: f32 = 0.078f32;
    const K_M00: f32 = 0.30f32;
    const K_M01: f32 = 1.0f32 - K_M02 - K_M00;
    const K_M12: f32 = 0.078f32;
    const K_M10: f32 = 0.23f32;
    const K_M11: f32 = 1.0f32 - K_M12 - K_M10;
    const K_M20: f32 = 0.243_422_69_f32;
    const K_M21: f32 = 0.204_767_45_f32;
    const K_M22: f32 = 1.0f32 - K_M20 - K_M21;
    const K_B0: f32 = 0.003_793_073_4_f32;
    let absorbance_bias = -cbrtf(K_B0);
    let mixed = [
        K_M00.mul_add(rgb[0], K_M01.mul_add(rgb[1], K_M02.mul_add(rgb[2], K_B0))),
        K_M10.mul_add(rgb[0], K_M11.mul_add(rgb[1], K_M12.mul_add(rgb[2], K_B0))),
        K_M20.mul_add(rgb[0], K_M21.mul_add(rgb[1], K_M22.mul_add(rgb[2], K_B0))),
    ]
    .map(|mixed| cbrtf(if mixed < 0.0 { 0.0 } else { mixed }) + absorbance_bias);
    let xyb = [
        0.5f32 * (mixed[0] - mixed[1]),
        0.5f32 * (mixed[0] + mixed[1]),
        mixed[2],
    ];
    [
        xyb[0].mul_add(14.0, 0.42),
        xyb[1] + 0.01,
        (xyb[2] - xyb[1]) + 0.55,
    ]
}

/// yuvxyb-math's `cbrtf` with its `fastmath` feature (0.1.1, MIT), a port of FreeBSD's
/// `s_cbrtf.c` (Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved. Developed at
/// SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute this
/// software is freely granted, provided that this notice is preserved), operation for operation.
#[inline(always)]
fn cbrtf(x: f32) -> f32 {
    // B1 = (127-127.0/3-0.03306235651)*2**23
    const B1: u32 = 709_958_130;
    let ui = x.to_bits();
    let hx = (ui & 0x7FFF_FFFF) / 3 + B1;
    let ui = (ui & 0x8000_0000) | hx;
    let x = f64::from(x);
    // Two Newton steps in double precision; rounding to 24 bits is then exact.
    let mut t = f64::from(f32::from_bits(ui));
    let mut r = t * t * t;
    t = t * (x + x + r) / (x + r + r);
    r = t * t * t;
    t = t * (x + x + r) / (x + r + r);
    t as f32
}

/// Each 8-bit sRGB value in linear light, as the crate converts it (`Rgb` with the sRGB transfer
/// and BT.709 primaries): the crate's own result for each of the 256 values.
fn srgb_to_linear() -> &'static [f32; 256] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let ramp = (0..=255u8)
            .map(|value| {
                let value = f32::from(value) / 255.0;
                [value, value, value]
            })
            .collect();
        let ramp = ssimulacra2::Rgb::new(
            ramp,
            256,
            1,
            ssimulacra2::TransferCharacteristic::SRGB,
            ssimulacra2::ColorPrimaries::BT709,
        )
        .expect("a 256x1 ramp");
        let linear = ssimulacra2::LinearRgb::try_from(ramp).expect("sRGB converts to linear");
        let mut table = [0.0f32; 256];
        for (entry, pixel) in table.iter_mut().zip(linear.data()) {
            *entry = pixel[0];
        }
        table
    })
}

/// `downscale_by_2` of `bitmap` in linear light, without holding it in linear light whole: each
/// row of the result converts the two rows it averages.
fn halve_bitmap(bitmap: &Bitmap) -> ssimulacra2::LinearRgb {
    use rayon::prelude::*;
    const SCALE: usize = 2;
    let (in_w, in_h) = (bitmap.width, bitmap.height);
    let out_w = in_w.div_ceil(SCALE);
    let out_h = in_h.div_ceil(SCALE);
    let mut out_data = vec![[0.0f32; 3]; out_w * out_h];
    let normalize = 1f32 / (SCALE * SCALE) as f32;
    out_data
        .par_chunks_exact_mut(out_w)
        .enumerate()
        .for_each_init(
            || [vec![[0f32; 3]; in_w], vec![[0f32; 3]; in_w]],
            |rows, (oy, out_row)| {
                for (iy, row) in rows.iter_mut().enumerate() {
                    bitmap.linear_row((oy * SCALE + iy).min(in_h - 1), row);
                }
                for (ox, out_pix) in out_row.iter_mut().enumerate() {
                    for c in 0..3 {
                        let mut sum = 0f32;
                        for row in rows.iter() {
                            for ix in 0..SCALE {
                                let x = (ox * SCALE + ix).min(in_w - 1);
                                sum += row[x][c];
                            }
                        }
                        out_pix[c] = sum * normalize;
                    }
                }
            },
        );
    ssimulacra2::LinearRgb::new(out_data, out_w, out_h).expect("Resolution and data size match")
}

/// The `ssimulacra2` crate's blur (0.5.1: `Blur` with its `RecursiveGaussian`, BSD-2-Clause,
/// Copyright (c) the rust-av developers), operation for operation, with its constants as the
/// crate's build script writes them for sigma 1.5: its row recursion, eight rows side by side, and
/// its column recursion, columns side by side, each over a run of positions from where the last
/// left it, so that SSIMULACRA2 filters a plane a tile at a time (`ScaleGrid`). Every row and every
/// column is filtered on its own, in the same order of operations, so a plane comes out the same
/// to the last bit.
mod gaussian {
    pub(super) const RADIUS: isize = 5;
    const VERT_MUL_IN_1: f32 = 0.055_295_236;
    const VERT_MUL_IN_3: f32 = -0.058_836_687;
    const VERT_MUL_IN_5: f32 = 0.012_955_819;
    const VERT_MUL_PREV_1: f32 = -1.902_113_1;
    const VERT_MUL_PREV_3: f32 = -1.175_570_5;
    const VERT_MUL_PREV_5: f32 = -0.000_000_000_000_000_122_464_69;
    const MUL_IN_1: f32 = 0.055_295_236;
    const MUL_IN_3: f32 = -0.058_836_687;
    const MUL_IN_5: f32 = 0.012_955_819;
    const MUL_PREV_1: f32 = 1.902_113_1;
    const MUL_PREV_3: f32 = 1.175_570_5;
    const MUL_PREV_5: f32 = 0.000_000_000_000_000_122_464_69;
    const MUL_PREV2_1: f32 = -1.0;
    const MUL_PREV2_3: f32 = -1.0;
    const MUL_PREV2_5: f32 = -1.0;

    /// Rows the horizontal pass filters together, one in each lane, so that while the recursion
    /// of one row waits on its previous sample the others compute: each lane does exactly what
    /// the crate's `RecursiveGaussian::horizontal_row` does to its row, in the same order.
    pub(super) const LANES: usize = 8;

    /// `RecursiveGaussian::horizontal_row` of LANES rows at once over the positions `steps` (the
    /// crate starts at -RADIUS + 1), each lane doing exactly what the crate does to its row, in
    /// the same order: `state` is the recursion's `prev` and then `prev2` of its three filters,
    /// carried from the position before (zeros before the first), `taps[i]` holds sample
    /// `start + i` of each row, every sample the steps read (zeros outside the picture, as the
    /// crate reads there), and `output[n - output_start]` takes position `n`'s result from
    /// `output_start` on.
    #[allow(clippy::int_plus_one)]
    pub(super) fn horizontal_run(
        taps: &[[f32; LANES]],
        start: isize,
        steps: std::ops::Range<isize>,
        state: &mut [[f32; LANES]; 6],
        output: &mut [[f32; LANES]],
        output_start: isize,
    ) {
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        const ZERO: [f32; LANES] = [0f32; LANES];
        let [mut prev_1, mut prev_3, mut prev_5, mut prev2_1, mut prev2_3, mut prev2_5] = *state;
        debug_assert!(steps.start - RADIUS - 1 >= start);
        debug_assert!(steps.end + RADIUS - 1 <= start + taps.len() as isize);

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            use std::arch::aarch64::*;
            let mul_in_1 = vdupq_n_f32(MUL_IN_1);
            let mul_in_3 = vdupq_n_f32(MUL_IN_3);
            let mul_in_5 = vdupq_n_f32(MUL_IN_5);
            let mul_prev_1 = vdupq_n_f32(MUL_PREV_1);
            let mul_prev_3 = vdupq_n_f32(MUL_PREV_3);
            let mul_prev_5 = vdupq_n_f32(MUL_PREV_5);
            let mul_prev2_1 = vdupq_n_f32(MUL_PREV2_1);
            let mul_prev2_3 = vdupq_n_f32(MUL_PREV2_3);
            let mul_prev2_5 = vdupq_n_f32(MUL_PREV2_5);

            let mut p1_lo = vld1q_f32(prev_1.as_ptr());
            let mut p1_hi = vld1q_f32(prev_1.as_ptr().add(4));
            let mut p3_lo = vld1q_f32(prev_3.as_ptr());
            let mut p3_hi = vld1q_f32(prev_3.as_ptr().add(4));
            let mut p5_lo = vld1q_f32(prev_5.as_ptr());
            let mut p5_hi = vld1q_f32(prev_5.as_ptr().add(4));
            let mut p21_lo = vld1q_f32(prev2_1.as_ptr());
            let mut p21_hi = vld1q_f32(prev2_1.as_ptr().add(4));
            let mut p23_lo = vld1q_f32(prev2_3.as_ptr());
            let mut p23_hi = vld1q_f32(prev2_3.as_ptr().add(4));
            let mut p25_lo = vld1q_f32(prev2_5.as_ptr());
            let mut p25_hi = vld1q_f32(prev2_5.as_ptr().add(4));

            for n in steps {
                let left = taps.as_ptr().add((n - RADIUS - 1 - start) as usize) as *const f32;
                let right = taps.as_ptr().add((n + RADIUS - 1 - start) as usize) as *const f32;
                let sum_lo = vaddq_f32(vld1q_f32(left), vld1q_f32(right));
                let sum_hi = vaddq_f32(vld1q_f32(left.add(4)), vld1q_f32(right.add(4)));

                let mut o1_lo = vmulq_f32(sum_lo, mul_in_1);
                let mut o3_lo = vmulq_f32(sum_lo, mul_in_3);
                let mut o5_lo = vmulq_f32(sum_lo, mul_in_5);
                o1_lo = vfmaq_f32(o1_lo, mul_prev2_1, p21_lo);
                o3_lo = vfmaq_f32(o3_lo, mul_prev2_3, p23_lo);
                o5_lo = vfmaq_f32(o5_lo, mul_prev2_5, p25_lo);
                p21_lo = p1_lo;
                p23_lo = p3_lo;
                p25_lo = p5_lo;
                o1_lo = vfmaq_f32(o1_lo, mul_prev_1, p1_lo);
                o3_lo = vfmaq_f32(o3_lo, mul_prev_3, p3_lo);
                o5_lo = vfmaq_f32(o5_lo, mul_prev_5, p5_lo);
                p1_lo = o1_lo;
                p3_lo = o3_lo;
                p5_lo = o5_lo;

                let mut o1_hi = vmulq_f32(sum_hi, mul_in_1);
                let mut o3_hi = vmulq_f32(sum_hi, mul_in_3);
                let mut o5_hi = vmulq_f32(sum_hi, mul_in_5);
                o1_hi = vfmaq_f32(o1_hi, mul_prev2_1, p21_hi);
                o3_hi = vfmaq_f32(o3_hi, mul_prev2_3, p23_hi);
                o5_hi = vfmaq_f32(o5_hi, mul_prev2_5, p25_hi);
                p21_hi = p1_hi;
                p23_hi = p3_hi;
                p25_hi = p5_hi;
                o1_hi = vfmaq_f32(o1_hi, mul_prev_1, p1_hi);
                o3_hi = vfmaq_f32(o3_hi, mul_prev_3, p3_hi);
                o5_hi = vfmaq_f32(o5_hi, mul_prev_5, p5_hi);
                p1_hi = o1_hi;
                p3_hi = o3_hi;
                p5_hi = o5_hi;

                if n >= output_start {
                    let dst = output.as_mut_ptr().add((n - output_start) as usize) as *mut f32;
                    vst1q_f32(dst, vaddq_f32(vaddq_f32(o1_lo, o3_lo), o5_lo));
                    vst1q_f32(dst.add(4), vaddq_f32(vaddq_f32(o1_hi, o3_hi), o5_hi));
                }
            }
            vst1q_f32(prev_1.as_mut_ptr(), p1_lo);
            vst1q_f32(prev_1.as_mut_ptr().add(4), p1_hi);
            vst1q_f32(prev_3.as_mut_ptr(), p3_lo);
            vst1q_f32(prev_3.as_mut_ptr().add(4), p3_hi);
            vst1q_f32(prev_5.as_mut_ptr(), p5_lo);
            vst1q_f32(prev_5.as_mut_ptr().add(4), p5_hi);
            vst1q_f32(prev2_1.as_mut_ptr(), p21_lo);
            vst1q_f32(prev2_1.as_mut_ptr().add(4), p21_hi);
            vst1q_f32(prev2_3.as_mut_ptr(), p23_lo);
            vst1q_f32(prev2_3.as_mut_ptr().add(4), p23_hi);
            vst1q_f32(prev2_5.as_mut_ptr(), p25_lo);
            vst1q_f32(prev2_5.as_mut_ptr().add(4), p25_hi);
        }

        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        for n in steps {
            let left_val = taps[(n - RADIUS - 1 - start) as usize];
            let right_val = taps[(n + RADIUS - 1 - start) as usize];
            let mut result = ZERO;
            for lane in 0..LANES {
                let sum = left_val[lane] + right_val[lane];

                let mut out_1 = sum * MUL_IN_1;
                let mut out_3 = sum * MUL_IN_3;
                let mut out_5 = sum * MUL_IN_5;

                out_1 = MUL_PREV2_1.mul_add(prev2_1[lane], out_1);
                out_3 = MUL_PREV2_3.mul_add(prev2_3[lane], out_3);
                out_5 = MUL_PREV2_5.mul_add(prev2_5[lane], out_5);
                prev2_1[lane] = prev_1[lane];
                prev2_3[lane] = prev_3[lane];
                prev2_5[lane] = prev_5[lane];

                out_1 = MUL_PREV_1.mul_add(prev_1[lane], out_1);
                out_3 = MUL_PREV_3.mul_add(prev_3[lane], out_3);
                out_5 = MUL_PREV_5.mul_add(prev_5[lane], out_5);
                prev_1[lane] = out_1;
                prev_3[lane] = out_3;
                prev_5[lane] = out_5;

                result[lane] = out_1 + out_3 + out_5;
            }
            if n >= output_start {
                output[(n - output_start) as usize] = result;
            }
        }
        *state = [prev_1, prev_3, prev_5, prev2_1, prev2_3, prev2_5];
    }

    /// `RecursiveGaussian::vertical_pass` over `N` columns for a run of steps, the columns side by
    /// side and the filters' state in registers: `state` is the three filters' `prev` and then
    /// their `prev2`, carried from the run before (zeros before the first), `rows` where in `held`
    /// each step reads its row pass's rows RADIUS + 1 above and RADIUS - 1 below the row it puts
    /// out, `offset` further on (None outside the picture: zeros, as the crate reads there), and
    /// `out` takes each step's row.
    pub(super) fn vertical_run<const N: usize>(
        state: &mut [[f32; N]; 6],
        held: &[f32],
        offset: usize,
        rows: &[(Option<usize>, Option<usize>)],
        out: &mut [[f32; N]],
    ) {
        let [mut prev1, mut prev3, mut prev5, mut prev2_1, mut prev2_3, mut prev2_5] = *state;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if N % 4 == 0 {
            unsafe {
                use std::arch::aarch64::*;
                let vmp1 = vdupq_n_f32(VERT_MUL_PREV_1);
                let vmp3 = vdupq_n_f32(VERT_MUL_PREV_3);
                let vmp5 = vdupq_n_f32(VERT_MUL_PREV_5);
                let vmi1 = vdupq_n_f32(VERT_MUL_IN_1);
                let vmi3 = vdupq_n_f32(VERT_MUL_IN_3);
                let vmi5 = vdupq_n_f32(VERT_MUL_IN_5);
                let zero = vdupq_n_f32(0.0);

                let mut base = 0usize;
                while base < N {
                    let mut p1 = vld1q_f32(prev1.as_ptr().add(base));
                    let mut p3 = vld1q_f32(prev3.as_ptr().add(base));
                    let mut p5 = vld1q_f32(prev5.as_ptr().add(base));
                    let mut p21 = vld1q_f32(prev2_1.as_ptr().add(base));
                    let mut p23 = vld1q_f32(prev2_3.as_ptr().add(base));
                    let mut p25 = vld1q_f32(prev2_5.as_ptr().add(base));
                    let col_off = offset + base;
                    for (&(top, bottom), out_row) in rows.iter().zip(out.iter_mut()) {
                        let vt = match top {
                            Some(at) => vld1q_f32(held.as_ptr().add(at + col_off)),
                            None => zero,
                        };
                        let vb = match bottom {
                            Some(at) => vld1q_f32(held.as_ptr().add(at + col_off)),
                            None => zero,
                        };
                        let sum = vaddq_f32(vt, vb);
                        let o1 = vfmsq_f32(vnegq_f32(vfmaq_f32(p21, p1, vmp1)), vnegq_f32(sum), vmi1);
                        let o3 = vfmsq_f32(vnegq_f32(vfmaq_f32(p23, p3, vmp3)), vnegq_f32(sum), vmi3);
                        let o5 = vfmsq_f32(vnegq_f32(vfmaq_f32(p25, p5, vmp5)), vnegq_f32(sum), vmi5);
                        p21 = p1;
                        p23 = p3;
                        p25 = p5;
                        p1 = o1;
                        p3 = o3;
                        p5 = o5;
                        vst1q_f32(
                            out_row.as_mut_ptr().add(base),
                            vaddq_f32(vaddq_f32(o1, o3), o5),
                        );
                    }
                    vst1q_f32(prev1.as_mut_ptr().add(base), p1);
                    vst1q_f32(prev3.as_mut_ptr().add(base), p3);
                    vst1q_f32(prev5.as_mut_ptr().add(base), p5);
                    vst1q_f32(prev2_1.as_mut_ptr().add(base), p21);
                    vst1q_f32(prev2_3.as_mut_ptr().add(base), p23);
                    vst1q_f32(prev2_5.as_mut_ptr().add(base), p25);
                    base += 4;
                }
                *state = [prev1, prev3, prev5, prev2_1, prev2_3, prev2_5];
                return;
            }
        }

        let read = |at: Option<usize>| -> [f32; N] {
            match at {
                Some(at) => held[at + offset..at + offset + N]
                    .try_into()
                    .expect("a whole chunk"),
                None => [0f32; N],
            }
        };
        for (&(top, bottom), out) in rows.iter().zip(out.iter_mut()) {
            let (top, bottom) = (read(top), read(bottom));
            for i in 0..N {
                let sum = top[i] + bottom[i];

                let o1 = prev1[i].mul_add(VERT_MUL_PREV_1, prev2_1[i]);
                let o3 = prev3[i].mul_add(VERT_MUL_PREV_3, prev2_3[i]);
                let o5 = prev5[i].mul_add(VERT_MUL_PREV_5, prev2_5[i]);

                let o1 = sum.mul_add(VERT_MUL_IN_1, -o1);
                let o3 = sum.mul_add(VERT_MUL_IN_3, -o3);
                let o5 = sum.mul_add(VERT_MUL_IN_5, -o5);

                prev2_1[i] = prev1[i];
                prev2_3[i] = prev3[i];
                prev2_5[i] = prev5[i];
                prev1[i] = o1;
                prev3[i] = o3;
                prev5[i] = o5;
                out[i] = o1 + o3 + o5;
            }
        }
        *state = [prev1, prev3, prev5, prev2_1, prev2_3, prev2_5];
    }
}

// The rest repeats the private steps of `ssimulacra2::compute_frame_ssimulacra2` (0.5.1,
// BSD-2-Clause, Copyright (c) the rust-av developers) operation for operation.

/// The crate's `downscale_by_2`, its output rows computed in parallel.
fn downscale_by_2(in_data: &ssimulacra2::LinearRgb) -> ssimulacra2::LinearRgb {
    use rayon::prelude::*;
    const SCALE: usize = 2;
    let in_w = in_data.width();
    let in_h = in_data.height();
    let out_w = in_w.div_ceil(SCALE);
    let out_h = in_h.div_ceil(SCALE);
    let mut out_data = vec![[0.0f32; 3]; out_w * out_h];
    let normalize = 1f32 / (SCALE * SCALE) as f32;
    let in_data = &in_data.data();
    out_data
        .par_chunks_exact_mut(out_w)
        .enumerate()
        .for_each(|(oy, out_row)| {
            for (ox, out_pix) in out_row.iter_mut().enumerate() {
                for c in 0..3 {
                    let mut sum = 0f32;
                    for iy in 0..SCALE {
                        for ix in 0..SCALE {
                            let x = (ox * SCALE + ix).min(in_w - 1);
                            let y = (oy * SCALE + iy).min(in_h - 1);
                            let in_pix = in_data[y * in_w + x];
                            sum += in_pix[c];
                        }
                    }
                    out_pix[c] = sum * normalize;
                }
            }
        });
    ssimulacra2::LinearRgb::new(out_data, out_w, out_h).expect("Resolution and data size match")
}

/// The crate's blur of `plane` (`width` x `height`), or with `square` of its square, whole: the
/// row passes LANES rows at a time and the column passes CHUNK columns at a time, each from the
/// start of its row or column to its end, as the tiles of a comparison run them (`ScaleGrid`).
fn blur_whole(plane: &[f32], width: usize, height: usize, square: bool) -> Vec<f32> {
    use rayon::prelude::*;
    let stride = width.next_multiple_of(CHUNK);
    let taps = WARM + width + RIGHT;
    let mut passes = vec![0f32; height * stride];
    passes
        .par_chunks_mut(LANES * stride)
        .enumerate()
        .for_each_init(
            || {
                (
                    vec![[0f32; LANES]; taps],
                    vec![[0f32; LANES]; width],
                    vec![0f32; width],
                )
            },
            |(samples, output, zeros), (group, rows)| {
                let lanes = rows.len() / stride;
                let sources: [&[f32]; LANES] = std::array::from_fn(|lane| {
                    if lane < lanes {
                        &plane[(group * LANES + lane) * width..][..width]
                    } else {
                        &zeros[..]
                    }
                });
                to_lanes(&sources, &mut samples[WARM..WARM + width]);
                if square {
                    for sample in &mut samples[WARM..WARM + width] {
                        #[allow(clippy::needless_range_loop)]
                        for lane in 0..LANES {
                            sample[lane] = sample[lane] * sample[lane];
                        }
                    }
                }
                gaussian::horizontal_run(
                    samples,
                    -(WARM as isize),
                    1 - gaussian::RADIUS..width as isize,
                    &mut [[0.0; LANES]; 6],
                    output,
                    0,
                );
                let mut chunks = rows.chunks_exact_mut(stride);
                let mut targets: [&mut [f32]; LANES] =
                    std::array::from_fn(|_| match chunks.next() {
                        Some(row) => &mut row[..width],
                        None => &mut [],
                    });
                from_lanes(output, &mut targets);
            },
        );
    let row_at = |y: isize| {
        (0..height as isize)
            .contains(&y)
            .then(|| y as usize * stride)
    };
    let rows = (1 - gaussian::RADIUS..height as isize)
        .map(|y| {
            (
                row_at(y - gaussian::RADIUS - 1),
                row_at(y + gaussian::RADIUS - 1),
            )
        })
        .collect::<Vec<_>>();
    let columns = (0..stride / CHUNK)
        .into_par_iter()
        .map(|chunk| {
            let mut out = vec![[0f32; CHUNK]; rows.len()];
            gaussian::vertical_run(
                &mut [[0.0; CHUNK]; 6],
                &passes,
                chunk * CHUNK,
                &rows,
                &mut out,
            );
            out
        })
        .collect::<Vec<_>>();
    drop(passes);
    let mut blurred = vec![0f32; width * height];
    blurred
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (chunk, out) in columns.iter().enumerate() {
                let first = chunk * CHUNK;
                let count = CHUNK.min(width - first);
                row[first..first + count].copy_from_slice(&out[y + RADIUS - 1][..count]);
            }
        });
    blurred
}

/// Columns of a tile of a scale: the scale is worked out a tile at a time (`ScaleGrid`).
const TILE_COLUMNS: usize = 256;
/// Rows of a tile, a whole number of LANES.
const TILE_ROWS: usize = 16;
/// Blocks below which a scale keeps its edges in two slots (`ScaleGrid::slots`).
const NARROW_BLOCKS: usize = 16;
/// Columns a column pass filters side by side, its state in registers down a tile.
const CHUNK: usize = 16;
const RADIUS: usize = gaussian::RADIUS as usize;
/// Rows of the row passes a tile's column steps read above it: a step reads the row RADIUS + 1
/// above the row it puts out, which is RADIUS - 1 rows above the lowest row it reads.
const HISTORY: usize = 2 * RADIUS;
/// Rows of the candidate's XYB planes a tile's terms read above it: it puts out the rows from
/// RADIUS - 1 above its first, which waited for its rows.
const XYB_HISTORY: usize = RADIUS - 1;
/// Rows a block holds of each row pass and of the candidate's XYB planes: a ring, a row at its
/// row number's place in it, of the rows a tile reads.
const PASS_RING: usize = HISTORY + TILE_ROWS;
const XYB_RING: usize = XYB_HISTORY + TILE_ROWS;
/// Column steps a tile takes, and rows it puts out, at most: the first tile of a column of tiles
/// warms the column passes up with RADIUS - 1 steps above the picture, the last puts out the
/// RADIUS - 1 rows that wait for rows below the picture, which are zero.
const STEPS: usize = TILE_ROWS + RADIUS - 1;
/// Samples a tile's row passes read left of the tile (RADIUS + 1) and right of it (RADIUS - 1).
/// Its taps start WARM left of it: the first tile's row passes warm up from RADIUS - 1 left of the
/// picture, as the crate's do, and read RADIUS + 1 left of that.
const LEFT: usize = RADIUS + 1;
const RIGHT: usize = RADIUS - 1;
const WARM: usize = LEFT + RADIUS - 1;
const LANES: usize = gaussian::LANES;

/// The planes SSIMULACRA2 blurs at each scale, for each channel: the reference's plane and the
/// candidate's (their means), the squares of each and their product.
const BLURRED: usize = 5;
const MU1: usize = 0;
const MU2: usize = 1;
const SIGMA11: usize = 2;
const SIGMA22: usize = 3;
const SIGMA12: usize = 4;
/// The planes blurred at each scale, channel after channel.
const JOBS: usize = 3 * BLURRED;

/// The crate's `ssim_map` and `edge_diff_map` of each scale of `candidates` against `references`,
/// the reference's XYB planes at the same scales: the scales' grids of tiles (`ScaleGrid`) on
/// rayon's threads, each tile as soon as the tiles it continues are done.
fn scale_scores(
    references: &[ReferenceScale],
    candidates: &[LinearScale],
) -> Vec<([f64; 6], [f64; 12])> {
    let grids = references
        .iter()
        .zip(candidates)
        .map(|(reference, candidate)| ScaleGrid::new(reference, candidate))
        .collect::<Vec<_>>();
    let scratches = (0..rayon::current_num_threads())
        .map(|_| Mutex::new(TileScratch::default()))
        .collect::<Vec<_>>();
    rayon::scope(|scope| {
        for grid in &grids {
            let scratches = &scratches;
            scope.spawn(move |scope| grid.run_tile(scope, scratches, 0, 0));
        }
    });
    grids.iter().map(ScaleGrid::averages).collect()
}

use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Mutex, RwLock};

/// One scale of a comparison as a grid of tiles, TILE_COLUMNS wide (a column of tiles is a
/// block) and TILE_ROWS high (a row of tiles is a strip). A tile continues the row passes of the
/// tile on its left and the column passes of the one above, and waits for the one `slots` strips
/// above right as well, which has read the state of the row passes the tile would overwrite. A
/// strip's sums wait for its last tile and the strip's sums above, and add the terms in the
/// crate's order: row after row, each row from left to right. No thread waits for a whole strip.
struct ScaleGrid<'a> {
    reference: &'a [Vec<f32>; 3],
    /// The reference's blurred means and squares, when it keeps them: the tiles then filter only
    /// the candidate's planes and the cross product.
    kept: Option<&'a [[Vec<f32>; 3]; 2]>,
    candidate: &'a LinearScale<'a>,
    width: usize,
    height: usize,
    blocks: usize,
    strips: usize,
    /// What each block keeps down the scale.
    columns: Vec<Mutex<ColumnState>>,
    /// The row passes' state at each block's right edge, for the tile right of it: for each group
    /// of LANES rows of the strip and each blurred plane, in `slots` by strip. A tile waits for
    /// the tile `slots` strips above right of it, which has read what it overwrites: with two, on
    /// a scale of few blocks, about twice as many tiles run at once.
    edges: Vec<Mutex<Vec<[[f32; LANES]; 6]>>>,
    slots: usize,
    /// Strips of tiles whose terms wait to be added up at most: a strip's first tile waits for
    /// the sums of the strip `depth` above it. The last tile of a strip is done about as many
    /// strips after its first as there are blocks (half as many with one slot), and the first
    /// tiles of the strips below go on meanwhile.
    depth: usize,
    /// Each block's terms of the last `depth` strips, until they are added up.
    terms: Vec<RwLock<Terms>>,
    sums: Mutex<Sums>,
    /// How many tiles and sums each tile, and each strip's sums, still waits for.
    tile_waits: Vec<AtomicUsize>,
    sum_waits: Vec<AtomicUsize>,
}

/// What a block keeps down the scale, for its next tile: its columns from `first`, the state of
/// the column passes, the row passes of the HISTORY rows above the tile and the tile's rows, the
/// candidate's XYB rows from XYB_HISTORY above (both in rings, `PASS_RING` and `XYB_RING`), and
/// room for a chunk's blurred rows and where its steps read. Rows are `stride` samples, a whole
/// number of chunks: the column passes read zeros past the picture.
struct ColumnState {
    first: usize,
    columns: usize,
    stride: usize,
    state: Vec<[[f32; CHUNK]; 6]>,
    passes: Vec<f32>,
    xyb: Vec<f32>,
    blurred: Vec<[f32; CHUNK]>,
    rows: Vec<(Option<usize>, Option<usize>)>,
}

/// A block's terms of the rows a tile put out: the quotient of each pixel's SSIM term and its edge
/// ratio less one, for each channel, STEPS rows of `columns`.
struct Terms {
    ssim: Vec<f32>,
    edge: Vec<f64>,
}

/// What a thread works in: the candidate's rows as XYB over a tile and the samples its row passes
/// read, a row in linear light, a channel's rows of the reference and of the candidate a lane
/// each, a blurred plane's lanes and its row pass, and a row of zeros.
#[derive(Default)]
struct TileScratch {
    xyb: Vec<f32>,
    linear: Vec<[f32; 3]>,
    one: Vec<[f32; LANES]>,
    two: Vec<[f32; LANES]>,
    input: Vec<[f32; LANES]>,
    output: Vec<[f32; LANES]>,
    zeros: Vec<f32>,
}

impl<'a> ScaleGrid<'a> {
    fn new(reference: &'a ReferenceScale, candidate: &'a LinearScale<'a>) -> Self {
        let (width, height) = candidate.size();
        let blocks = width.div_ceil(TILE_COLUMNS);
        let strips = height.div_ceil(TILE_ROWS);
        let slots = if blocks < NARROW_BLOCKS { 2 } else { 1 };
        let depth = if slots == 1 {
            blocks / 2 + 2
        } else {
            blocks + 2
        }
        .min(strips);
        let columns = (0..blocks)
            .map(|block| {
                let first = block * TILE_COLUMNS;
                let columns = TILE_COLUMNS.min(width - first);
                let stride = columns.next_multiple_of(CHUNK);
                Mutex::new(ColumnState {
                    first,
                    columns,
                    stride,
                    state: vec![[[0.0; CHUNK]; 6]; stride / CHUNK * JOBS],
                    passes: vec![0.0; JOBS * PASS_RING * stride],
                    xyb: vec![0.0; 3 * XYB_RING * columns],
                    blurred: vec![[0.0; CHUNK]; JOBS * STEPS],
                    rows: Vec::with_capacity(STEPS),
                })
            })
            .collect();
        let edges = (0..blocks * slots)
            .map(|_| Mutex::new(vec![[[0.0; LANES]; 6]; TILE_ROWS / LANES * JOBS]))
            .collect();
        let terms = (0..blocks * depth)
            .map(|index| {
                let columns = TILE_COLUMNS.min(width - index / depth * TILE_COLUMNS);
                RwLock::new(Terms {
                    ssim: vec![0.0; 3 * STEPS * columns],
                    edge: vec![0.0; 3 * STEPS * columns],
                })
            })
            .collect();
        let sums = Mutex::new(Sums::default());
        let tile_waits = (0..strips)
            .flat_map(|strip| {
                (0..blocks).map(move |block| {
                    let waits = usize::from(block > 0)
                        + usize::from(strip > 0)
                        + usize::from(strip >= slots && block + 1 < blocks)
                        + usize::from(block == 0 && strip >= depth);
                    AtomicUsize::new(waits)
                })
            })
            .collect();
        let sum_waits = (0..strips)
            .map(|strip| AtomicUsize::new(1 + usize::from(strip > 0)))
            .collect();
        Self {
            reference: &reference.planes,
            kept: reference.blurred.as_ref(),
            candidate,
            width,
            height,
            blocks,
            strips,
            columns,
            edges,
            slots,
            depth,
            terms,
            sums,
            tile_waits,
            sum_waits,
        }
    }

    /// The first row a strip's tiles put out and the last: the rows whose lowest row of the row
    /// passes is in the strip; the last strip also the rows that wait for rows below the picture.
    fn output_rows(&self, strip: usize) -> (usize, usize) {
        let top = strip * TILE_ROWS;
        let bottom = (top + TILE_ROWS).min(self.height);
        let last = if bottom == self.height {
            self.height - 1
        } else {
            bottom - RADIUS
        };
        (top.saturating_sub(RADIUS - 1), last)
    }

    /// Tile (`block`, `strip`), then whatever it was the last to wait for: the first tile of it
    /// on this thread, preferring the next tile down the block, and the others spawned, so that
    /// a thread goes on with the work it makes ready instead of waking another for it.
    fn run_tile<'s>(
        &'s self,
        scope: &rayon::Scope<'s>,
        scratches: &'s [Mutex<TileScratch>],
        block: usize,
        strip: usize,
    ) {
        let mut tile = Some((block, strip));
        while let Some((block, strip)) = tile.take() {
            {
                let mut scratch = scratches
                    [rayon::current_thread_index().unwrap_or(0) % scratches.len()]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.tile(block, strip, &mut scratch);
            }
            let mut release = |block: usize, strip: usize| {
                if self.tile_waits[strip * self.blocks + block].fetch_sub(1, AtomicOrdering::AcqRel)
                    == 1
                {
                    if tile.is_none() {
                        tile = Some((block, strip));
                    } else {
                        scope.spawn(move |scope| self.run_tile(scope, scratches, block, strip));
                    }
                }
            };
            if strip + 1 < self.strips {
                release(block, strip + 1);
            }
            if block + 1 < self.blocks {
                release(block + 1, strip);
            }
            if block > 0 && strip + self.slots < self.strips {
                release(block - 1, strip + self.slots);
            }
            if block + 1 == self.blocks {
                self.release_sum(scope, scratches, strip);
            }
        }
    }

    fn release_sum<'s>(
        &'s self,
        scope: &rayon::Scope<'s>,
        scratches: &'s [Mutex<TileScratch>],
        strip: usize,
    ) {
        if self.sum_waits[strip].fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
            scope.spawn(move |scope| self.run_sum(scope, scratches, strip));
        }
    }

    /// The sums of strip `strip`, then whatever they were the last to wait for.
    fn run_sum<'s>(
        &'s self,
        scope: &rayon::Scope<'s>,
        scratches: &'s [Mutex<TileScratch>],
        strip: usize,
    ) {
        {
            let (first, last) = self.output_rows(strip);
            let terms = (0..self.blocks)
                .map(|block| {
                    self.terms[block * self.depth + strip % self.depth]
                        .read()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                })
                .collect::<Vec<_>>();
            self.sums
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .add(&terms, last + 1 - first);
        }
        if strip + 1 < self.strips {
            self.release_sum(scope, scratches, strip + 1);
        }
        let below = strip + self.depth;
        if below < self.strips
            && self.tile_waits[below * self.blocks].fetch_sub(1, AtomicOrdering::AcqRel) == 1
        {
            scope.spawn(move |scope| self.run_tile(scope, scratches, 0, below));
        }
    }

    /// One tile: the candidate's rows as XYB, the row passes of its blurred planes, a group of
    /// LANES rows at a time, the column steps its rows complete and the terms of the rows they put
    /// out.
    fn tile(&self, block: usize, strip: usize, scratch: &mut TileScratch) {
        let width = self.width;
        let top = strip * TILE_ROWS;
        let rows = TILE_ROWS.min(self.height - top);
        let mut column = self.columns[block]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let column = &mut *column;
        let (first, columns, stride) = (column.first, column.columns, column.stride);
        // The samples the row passes read, from WARM left of the tile on: those of the picture
        // from LEFT left of it to RIGHT right of it, and zeros.
        let taps = WARM + columns + RIGHT;
        let span = first.saturating_sub(LEFT)..(first + columns + RIGHT).min(width);
        let offset = span.start + WARM - first;
        let span_len = span.len();
        let TileScratch {
            xyb,
            linear,
            one,
            two,
            input,
            output,
            zeros,
        } = scratch;
        xyb.resize(3 * TILE_ROWS * span_len.max(1), 0.0);
        zeros.clear();
        zeros.resize(span_len, 0.0);
        for buffer in [&mut *one, &mut *two, &mut *input, &mut *output] {
            buffer.resize(taps, [0.0; LANES]);
        }
        for buffer in [&mut *one, &mut *two] {
            buffer[..offset].fill([0.0; LANES]);
            buffer[offset + span_len..taps].fill([0.0; LANES]);
        }
        let plane = TILE_ROWS * span_len;
        {
            let (plane_x, rest) = xyb.split_at_mut(plane);
            let (plane_y, plane_b) = rest.split_at_mut(plane);
            for row in 0..rows {
                let at = row * span_len..(row + 1) * span_len;
                self.candidate.xyb_span(
                    top + row,
                    span.clone(),
                    linear,
                    [
                        &mut plane_x[at.clone()],
                        &mut plane_y[at.clone()],
                        &mut plane_b[at],
                    ],
                );
            }
        }
        // The block's columns of them, for the terms.
        for c in 0..3 {
            for row in 0..rows {
                let from = &xyb[c * plane + row * span_len + first - span.start..][..columns];
                let slot = (top + row) % XYB_RING;
                column.xyb[(c * XYB_RING + slot) * columns..][..columns].copy_from_slice(from);
            }
        }
        let slot = strip % self.slots;
        let edge_in = (block > 0).then(|| {
            self.edges[(block - 1) * self.slots + slot]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let mut edge_out = (block + 1 < self.blocks).then(|| {
            self.edges[block * self.slots + slot]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let kept = self.kept.is_some();
        let pass_rows = PASS_RING;
        // The row passes start where the crate's do, RADIUS - 1 left of the picture, or where the
        // tile on the left stopped.
        let from = if block == 0 {
            1 - gaussian::RADIUS
        } else {
            first as isize
        };
        let to = (first + columns) as isize;
        for group in 0..rows.div_ceil(LANES) {
            let lanes = LANES.min(rows - group * LANES);
            for c in 0..3 {
                let reference_rows: [&[f32]; LANES] = std::array::from_fn(|lane| {
                    if lane < lanes {
                        &self.reference[c][(top + group * LANES + lane) * width + span.start..]
                            [..span_len]
                    } else {
                        &zeros[..]
                    }
                });
                let candidate_rows: [&[f32]; LANES] = std::array::from_fn(|lane| {
                    if lane < lanes {
                        &xyb[c * plane + (group * LANES + lane) * span_len..][..span_len]
                    } else {
                        &zeros[..]
                    }
                });
                to_lanes(&reference_rows, &mut one[offset..offset + span_len]);
                to_lanes(&candidate_rows, &mut two[offset..offset + span_len]);
                let (one, two) = (&one[..taps], &two[..taps]);
                for blurred in 0..BLURRED {
                    if kept && matches!(blurred, MU1 | SIGMA11) {
                        continue;
                    }
                    let job = c * BLURRED + blurred;
                    let samples: &[[f32; LANES]] = match blurred {
                        MU1 => one,
                        MU2 => two,
                        _ => {
                            for ((input, one), two) in
                                input[..taps].iter_mut().zip(one.iter()).zip(two.iter())
                            {
                                for lane in 0..LANES {
                                    input[lane] = match blurred {
                                        SIGMA11 => one[lane] * one[lane],
                                        SIGMA22 => two[lane] * two[lane],
                                        _ => one[lane] * two[lane],
                                    };
                                }
                            }
                            &input[..taps]
                        }
                    };
                    let mut state = match &edge_in {
                        Some(edge) => edge[group * JOBS + job],
                        None => [[0.0; LANES]; 6],
                    };
                    gaussian::horizontal_run(
                        samples,
                        first as isize - WARM as isize,
                        from..to,
                        &mut state,
                        &mut output[..columns],
                        first as isize,
                    );
                    if let Some(edge) = edge_out.as_mut() {
                        edge[group * JOBS + job] = state;
                    }
                    let pass = &mut column.passes[job * pass_rows * stride..][..pass_rows * stride];
                    // The ring's slots of the group's rows, in order of their rows.
                    let first_slot = (top + group * LANES) % pass_rows;
                    let (wrapped, straight) = pass.split_at_mut(first_slot * stride);
                    let mut slots = straight
                        .chunks_exact_mut(stride)
                        .chain(wrapped.chunks_exact_mut(stride));
                    let rows: [&mut [f32]; LANES] = std::array::from_fn(|lane| {
                        let target = slots.next().expect("a row a lane");
                        if lane < lanes {
                            &mut target[..columns]
                        } else {
                            &mut []
                        }
                    });
                    let mut rows = rows;
                    from_lanes(&output[..columns], &mut rows);
                }
            }
        }
        drop(edge_in);
        drop(edge_out);

        // The column steps that put out the rows from `out_first` to `out_last`, from `step_from`
        // (the first tile of a block warms the passes up above the picture).
        let (out_first, out_last) = self.output_rows(strip);
        let step_from = if strip == 0 {
            1 - gaussian::RADIUS
        } else {
            top as isize - (gaussian::RADIUS - 1)
        };
        let row_at = |y: isize| {
            (0..self.height as isize)
                .contains(&y)
                .then(|| y as usize % pass_rows * stride)
        };
        column.rows.clear();
        column.rows.extend((step_from..=out_last as isize).map(|y| {
            (
                row_at(y - gaussian::RADIUS - 1),
                row_at(y + gaussian::RADIUS - 1),
            )
        }));
        let warming = (out_first as isize - step_from) as usize;
        let mut terms = self.terms[block * self.depth + strip % self.depth]
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let terms = &mut *terms;
        for chunk in 0..stride / CHUNK {
            for ((job, state), blurred) in column.state[chunk * JOBS..][..JOBS]
                .iter_mut()
                .enumerate()
                .zip(column.blurred.chunks_exact_mut(STEPS))
            {
                if kept && matches!(job % BLURRED, MU1 | SIGMA11) {
                    continue;
                }
                gaussian::vertical_run(
                    state,
                    &column.passes,
                    job * pass_rows * stride + chunk * CHUNK,
                    &column.rows,
                    blurred,
                );
            }
            let offset = chunk * CHUNK;
            let count = CHUNK.min(columns - offset.min(columns));
            if count == 0 {
                continue;
            }
            for at in 0..=out_last - out_first {
                let y = out_first + at;
                tile_terms(
                    self.reference,
                    self.kept,
                    column,
                    terms,
                    width,
                    at,
                    y,
                    y % XYB_RING,
                    offset,
                    count,
                    warming + at,
                );
            }
        }
    }

    /// Each sum as the crate's `ssim_map` and `edge_diff_map` end it.
    fn averages(&self) -> ([f64; 6], [f64; 12]) {
        let one_per_pixels = 1.0f64 / (self.width * self.height) as f64;
        let mut avg_ssim = [0f64; 3 * 2];
        let mut avg_edgediff = [0f64; 3 * 4];
        let sums = self
            .sums
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for c in 0..3 {
            let sum1 = sums.ssim[c];
            avg_ssim[c * 2] = one_per_pixels * sum1[0];
            avg_ssim[c * 2 + 1] = (one_per_pixels * sum1[1]).sqrt().sqrt();
            let sum1 = sums.edge[c];
            avg_edgediff[c * 4] = one_per_pixels * sum1[0];
            avg_edgediff[c * 4 + 1] = (one_per_pixels * sum1[1]).sqrt().sqrt();
            avg_edgediff[c * 4 + 2] = one_per_pixels * sum1[2];
            avg_edgediff[c * 4 + 3] = (one_per_pixels * sum1[3]).sqrt().sqrt();
        }
        (avg_ssim, avg_edgediff)
    }
}

/// The terms of row `y`, the tile's `at`th row put out (its candidate's XYB row at slot `xyb_row`
/// of the block's ring), at `count` of the block's columns from `offset`, from the chunk's blurred
/// rows of step `step` (and the reference's, where it keeps them), as the crate's `ssim_map` and
/// `edge_diff_map` compute them before they add them up.
#[allow(clippy::too_many_arguments)]
fn tile_terms(
    reference: &[Vec<f32>; 3],
    kept: Option<&[[Vec<f32>; 3]; 2]>,
    column: &ColumnState,
    terms: &mut Terms,
    width: usize,
    at: usize,
    y: usize,
    xyb_row: usize,
    offset: usize,
    count: usize,
    step: usize,
) {
    const C2: f32 = 0.0009f32;
    let columns = column.columns;
    for c in 0..3 {
        let plane = c * BLURRED * STEPS + step;
        let from = y * width + column.first + offset;
        let (m1, s11): (&[f32], &[f32]) = match kept {
            Some([means, squares]) => (&means[c][from..][..count], &squares[c][from..][..count]),
            None => (
                &column.blurred[plane + MU1 * STEPS][..count],
                &column.blurred[plane + SIGMA11 * STEPS][..count],
            ),
        };
        let m2 = &column.blurred[plane + MU2 * STEPS];
        let s22 = &column.blurred[plane + SIGMA22 * STEPS];
        let s12 = &column.blurred[plane + SIGMA12 * STEPS];
        let row1 = &reference[c][from..][..count];
        let row2 = &column.xyb[(c * XYB_RING + xyb_row) * columns + offset..][..count];
        let at = (c * STEPS + at) * columns + offset;
        let ssim = &mut terms.ssim[at..at + count];
        let edge = &mut terms.edge[at..at + count];
        for x in 0..count {
            let mu1 = m1[x];
            let mu2 = m2[x];
            let mu11 = mu1 * mu1;
            let mu22 = mu2 * mu2;
            let mu12 = mu1 * mu2;
            let mu_diff = mu1 - mu2;
            let num_m = mu_diff.mul_add(-mu_diff, 1.0f32);
            let num_s = 2f32.mul_add(s12[x] - mu12, C2);
            let denom_s = (s11[x] - mu11) + (s22[x] - mu22) + C2;
            ssim[x] = (num_m * num_s) / denom_s;
            edge[x] = (1.0 + f64::from((row2[x] - m2[x]).abs()))
                / (1.0 + f64::from((row1[x] - m1[x]).abs()))
                - 1.0;
        }
    }
}

/// The sums of a scale, as the crate's `ssim_map` and `edge_diff_map` add them up: for each
/// channel, SSIM's and the edge differences'.
#[derive(Default)]
struct Sums {
    ssim: [[f64; 2]; 3],
    edge: [[f64; 4]; 3],
}

impl Sums {
    /// Adds the terms of the first `rows` rows the blocks put out, row after row, each row from
    /// left to right, as the crate adds them: each of the eighteen sums takes its terms in the
    /// crate's order, and the sums go on side by side, so that one sum's additions do not wait
    /// for each other.
    fn add(&mut self, blocks: &[std::sync::RwLockReadGuard<Terms>], rows: usize) {
        let (mut ssim_sums, mut edge_sums) = (self.ssim, self.edge);
        for at in 0..rows {
            for terms in blocks {
                let columns = terms.ssim.len() / (3 * STEPS);
                for c in 0..3 {
                    let ssim = &terms.ssim[(c * STEPS + at) * columns..][..columns];
                    let edge = &terms.edge[(c * STEPS + at) * columns..][..columns];
                    let mut s0 = ssim_sums[c][0];
                    let mut s1 = ssim_sums[c][1];
                    let mut e0 = edge_sums[c][0];
                    let mut e1 = edge_sums[c][1];
                    let mut e2 = edge_sums[c][2];
                    let mut e3 = edge_sums[c][3];
                    for (&sv, &d1) in ssim.iter().zip(edge.iter()) {
                        let d = (1.0f64 - f64::from(sv)).max(0.0);
                        let d2 = d * d;
                        s0 += d;
                        s1 += d2 * d2;
                        if d1 > 0.0 {
                            let a2 = d1 * d1;
                            e0 += d1;
                            e1 += a2 * a2;
                        } else if d1 < 0.0 {
                            let l = -d1;
                            let l2 = l * l;
                            e2 += l;
                            e3 += l2 * l2;
                        }
                    }
                    ssim_sums[c][0] = s0;
                    ssim_sums[c][1] = s1;
                    edge_sums[c][0] = e0;
                    edge_sums[c][1] = e1;
                    edge_sums[c][2] = e2;
                    edge_sums[c][3] = e3;
                }
            }
        }
        (self.ssim, self.edge) = (ssim_sums, edge_sums);
    }
}

/// `rows` side by side as the row recursion takes them: `lanes[x][lane]` is sample `x` of row
/// `lane`, every row `lanes.len()` long; eight samples of each row at a time, which the compiler
/// turns into transposes in registers.
fn to_lanes(rows: &[&[f32]; LANES], lanes: &mut [[f32; LANES]]) {
    let width = lanes.len();
    let whole = width / LANES * LANES;
    for (tile, out) in lanes[..whole].chunks_exact_mut(LANES).enumerate() {
        let x = tile * LANES;
        let block: [[f32; LANES]; LANES] =
            std::array::from_fn(|lane| rows[lane][x..x + LANES].try_into().expect("a tile"));
        for (i, out) in out.iter_mut().enumerate() {
            *out = std::array::from_fn(|lane| block[lane][i]);
        }
    }
    for (x, out) in lanes.iter_mut().enumerate().skip(whole) {
        *out = std::array::from_fn(|lane| rows[lane][x]);
    }
}

/// The rows of `lanes` (`lanes[x][lane]` is sample `x` of row `lane`) written into `rows`; a lane
/// whose row is empty is not written.
fn from_lanes(lanes: &[[f32; LANES]], rows: &mut [&mut [f32]; LANES]) {
    let width = lanes.len();
    let whole = width / LANES * LANES;
    if rows.iter().all(|row| row.len() == width) {
        for (tile, block) in lanes[..whole].chunks_exact(LANES).enumerate() {
            let x = tile * LANES;
            for (lane, row) in rows.iter_mut().enumerate() {
                let out: &mut [f32; LANES] = (&mut row[x..x + LANES]).try_into().expect("a tile");
                *out = std::array::from_fn(|i| block[i][lane]);
            }
        }
        for (x, samples) in lanes.iter().enumerate().skip(whole) {
            for (lane, row) in rows.iter_mut().enumerate() {
                row[x] = samples[lane];
            }
        }
        return;
    }
    for (lane, row) in rows.iter_mut().enumerate() {
        for (sample, samples) in row.iter_mut().zip(lanes) {
            *sample = samples[lane];
        }
    }
}

/// The crate's `Msssim::score`: the weighted sum of the 108 sub-scores and its final mapping.
fn weighted_score(scales: &[([f64; 6], [f64; 12])]) -> f64 {
    const WEIGHT: [f64; 108] = [
        0.0,
        0.000_737_660_670_740_658_6,
        0.0,
        0.0,
        0.000_779_348_168_286_730_9,
        0.0,
        0.0,
        0.000_437_115_573_010_737_9,
        0.0,
        1.104_172_642_665_734_6,
        0.000_662_848_341_292_71,
        0.000_152_316_327_837_187_52,
        0.0,
        0.001_640_643_745_659_975_4,
        0.0,
        1.842_245_552_053_929_8,
        11.441_172_603_757_666,
        0.0,
        0.000_798_910_943_601_516_3,
        0.000_176_816_438_078_653,
        0.0,
        1.878_759_497_954_638_7,
        10.949_069_906_051_42,
        0.0,
        0.000_728_934_699_150_807_2,
        0.967_793_708_062_683_3,
        0.0,
        0.000_140_034_242_854_358_84,
        0.998_176_697_785_496_7,
        0.000_319_497_559_344_350_53,
        0.000_455_099_211_379_206_3,
        0.0,
        0.0,
        0.001_364_876_616_324_339_8,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        7.466_890_328_078_848,
        0.0,
        17.445_833_984_131_262,
        0.000_623_560_163_404_146_6,
        0.0,
        0.0,
        6.683_678_146_179_332,
        0.000_377_244_079_796_112_96,
        1.027_889_937_768_264,
        225.205_153_008_492_74,
        0.0,
        0.0,
        19.213_238_186_143_016,
        0.001_140_152_458_661_836_1,
        0.001_237_755_635_509_985,
        176.393_175_984_506_94,
        0.0,
        0.0,
        24.433_009_998_704_76,
        0.285_208_026_121_177_57,
        0.000_448_543_692_383_340_8,
        0.0,
        0.0,
        0.0,
        34.779_063_444_837_72,
        44.835_625_328_877_896,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.000_868_055_657_329_169_8,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.000_531_319_187_435_874_7,
        0.0,
        0.000_165_338_141_613_791_12,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.000_417_917_180_325_133_6,
        0.001_729_082_823_472_283_3,
        0.0,
        0.002_082_700_584_663_643_7,
        0.0,
        0.0,
        8.826_982_764_996_862,
        23.192_433_439_989_26,
        0.0,
        95.108_049_881_108_6,
        0.986_397_803_440_068_2,
        0.983_438_279_246_535_3,
        0.001_228_640_504_827_849_3,
        171.266_725_589_730_7,
        0.980_785_887_243_537_9,
        0.0,
        0.0,
        0.0,
        0.000_513_006_458_899_067_9,
        0.0,
        0.000_108_540_578_584_115_37,
    ];

    let mut ssim = 0.0f64;
    let mut i = 0usize;
    for c in 0..3 {
        for (avg_ssim, avg_edgediff) in scales {
            for n in 0..2 {
                ssim = WEIGHT[i].mul_add(avg_ssim[c * 2 + n].abs(), ssim);
                i += 1;
                ssim = WEIGHT[i].mul_add(avg_edgediff[c * 4 + n].abs(), ssim);
                i += 1;
                ssim = WEIGHT[i].mul_add(avg_edgediff[c * 4 + n + 2].abs(), ssim);
                i += 1;
            }
        }
    }

    ssim *= 0.956_238_261_683_484_4_f64;
    ssim = (6.248_496_625_763_138e-5 * ssim * ssim).mul_add(
        ssim,
        2.326_765_642_916_932f64.mul_add(ssim, -0.020_884_521_182_843_837 * ssim * ssim),
    );

    if ssim > 0.0f64 {
        ssim.powf(0.627_633_646_783_138_7)
            .mul_add(-10.0f64, 100.0f64)
    } else {
        100.0f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rgb(width: usize, height: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) * 3;
                let r = ((x * 255) / width.max(1)) as u8;
                let g = ((y * 255) / height.max(1)) as u8;
                let b = (((x ^ y).wrapping_mul(37)) & 255) as u8;
                rgb[idx] = r;
                rgb[idx + 1] = g;
                rgb[idx + 2] = b;
            }
        }
        rgb
    }

    fn distort_rgb(src: &[u8], amplitude: i32) -> Vec<u8> {
        let mut state = 0x7f4a_7c15_u32;
        let mut out = src.to_vec();
        let span = (2 * amplitude + 1) as u32;
        for sample in &mut out {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let delta = (state % span) as i32 - amplitude;
            *sample = (i32::from(*sample) + delta).clamp(0, 255) as u8;
        }
        out
    }

    fn crate_rgb(rgb: &[u8], width: usize, height: usize) -> ssimulacra2::Rgb {
        ssimulacra2::Rgb::new(
            rgb.chunks_exact(3)
                .map(|p| [f32::from(p[0]) / 255.0, f32::from(p[1]) / 255.0, f32::from(p[2]) / 255.0])
                .collect(),
            width,
            height,
            ssimulacra2::TransferCharacteristic::SRGB,
            ssimulacra2::ColorPrimaries::BT709,
        )
        .unwrap()
    }

    #[test]
    fn ruler_matches_ssimulacra2_crate_bit_exact_across_sizes_and_modes() {
        for (width, height) in [
            (8, 8),
            (9, 65),
            (65, 9),
            (128, 16),
            (129, 17),
            (256, 16),
            (257, 17),
            (300, 49),
            (513, 33),
        ] {
            let src = synthetic_rgb(width, height);
            let dst = distort_rgb(&src, 18);
            let expected = ssimulacra2::compute_frame_ssimulacra2(
                crate_rgb(&src, width, height),
                crate_rgb(&dst, width, height),
            )
            .unwrap();
            let rgba: Vec<u8> = dst
                .chunks_exact(3)
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect();
            let wider = width + 7;
            let mut strided = vec![11u8; wider * (height + 2) * 3];
            for (y, row) in dst.chunks_exact(width * 3).enumerate() {
                let at = ((y + 1) * wider + 3) * 3;
                strided[at..at + width * 3].copy_from_slice(row);
            }
            let candidates = [
                ("packed", Bitmap::packed(&dst, width, height)),
                ("rgba", Bitmap::rgba(&rgba, width, height)),
                (
                    "strided",
                    Bitmap {
                        samples: &strided[(wider + 3) * 3..],
                        width,
                        height,
                        channels: 3,
                        row_stride: wider * 3,
                    },
                ),
            ];
            let src_bmp = Bitmap::packed(&src, width, height);
            for keep_blurred in [false, true] {
                let reference = Ssimulacra2Reference::made(src_bmp, keep_blurred);
                for together in [false, true] {
                    for (name, cand) in candidates {
                        let got = reference.compare_scales(cand, together);
                        assert_eq!(
                            got.to_bits(),
                            expected.to_bits(),
                            "{width}x{height} {name} keep_blurred={keep_blurred} together={together}: got={got} expected={expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "manual benchmark: run with --ignored --nocapture"]
    fn bench_ruler_sizes() {
        use std::time::Instant;
        for (width, height, iters) in [(1024, 768, 10), (1920, 1080, 5)] {
            let src = synthetic_rgb(width, height);
            let dst = distort_rgb(&src, 16);
            let src_bmp = Bitmap::packed(&src, width, height);
            let dst_bmp = Bitmap::packed(&dst, width, height);

            let t0 = Instant::now();
            let ref_plain = Ssimulacra2Reference::of(src_bmp);
            let t_ref_plain = t0.elapsed();

            let t0 = Instant::now();
            let ref_search = Ssimulacra2Reference::for_search(src_bmp);
            let t_ref_search = t0.elapsed();

            // Warmup
            let s_plain = ref_plain.compare_bitmap(dst_bmp);
            let s_search = ref_search.compare_bitmap(dst_bmp);
            assert_eq!(s_plain.to_bits(), s_search.to_bits());

            let t0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(ref_plain.compare_bitmap(dst_bmp));
            }
            let t_cmp_plain = t0.elapsed() / iters;

            let t0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(ref_search.compare_bitmap(dst_bmp));
            }
            let t_cmp_search = t0.elapsed() / iters;

            let t0 = Instant::now();
            let s_crate = ssimulacra2::compute_frame_ssimulacra2(
                crate_rgb(&src, width, height),
                crate_rgb(&dst, width, height),
            )
            .unwrap();
            let t_crate = t0.elapsed();
            assert_eq!(s_plain.to_bits(), s_crate.to_bits());

            eprintln!(
                "[{width}x{height}] score={s_plain:.6} | ref_of={t_ref_plain:?} ref_search={t_ref_search:?} | cmp_of={t_cmp_plain:?} cmp_search={t_cmp_search:?} | crate={t_crate:?}"
            );
        }
    }
}
