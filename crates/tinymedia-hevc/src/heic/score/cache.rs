use super::*;

#[derive(Clone, Copy)]
pub(super) struct ChannelNeeds {
    pub(super) ssim: bool,
    pub(super) edge: bool,
}

impl ChannelNeeds {
    #[inline(always)]
    pub(super) const fn mean(self) -> bool {
        self.ssim || self.edge
    }
}

#[inline]
pub(super) fn num_scales(mut w: usize, mut h: usize) -> usize {
    let mut count = 0;
    for level in 0..NUM_SCALES {
        if w < 8 || h < 8 {
            break;
        }
        if level > 0 {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        count += 1;
    }
    count
}

#[inline]
pub(super) fn scale_needs(total_scales: usize, level: usize) -> [ChannelNeeds; 3] {
    std::array::from_fn(|c| {
        let base = (c * total_scales + level) * 6;
        ChannelNeeds {
            ssim: WEIGHT[base] != 0.0 || WEIGHT[base + 3] != 0.0,
            edge: WEIGHT[base + 1] != 0.0
                || WEIGHT[base + 2] != 0.0
                || WEIGHT[base + 4] != 0.0
                || WEIGHT[base + 5] != 0.0,
        }
    })
}

#[inline]
pub(super) fn max_channel_len(w0: usize, h0: usize, total_scales: usize, c: usize, ssim_only: bool) -> usize {
    let (mut w, mut h) = (w0, h0);
    for level in 0..total_scales {
        if level > 0 {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        let need = scale_needs(total_scales, level)[c];
        if if ssim_only { need.ssim } else { need.mean() } {
            return w * h;
        }
    }
    0
}

/// Non-owning view of an 8-bit 4:2:0 BT.709 limited-range picture.
#[derive(Clone, Copy)]
pub(in crate::heic) struct Yuv420Frame<'a> {
    pub planes: [&'a [u8]; 3],
    pub width: usize,
    pub height: usize,
    pub y_stride: usize,
    pub c_stride: usize,
}

impl Yuv420Frame<'_> {
    #[inline]
    pub(super) fn is_valid(&self) -> bool {
        if self.width < 8 || self.height < 8 {
            return false;
        }
        let cw = self.width >> 1;
        let ch = self.height >> 1;
        if self.y_stride < self.width || self.c_stride < cw {
            return false;
        }
        let y_needed = (self.height - 1) * self.y_stride + self.width;
        let c_needed = (ch - 1) * self.c_stride + cw;
        self.planes[0].len() >= y_needed
            && self.planes[1].len() >= c_needed
            && self.planes[2].len() >= c_needed
    }
}

pub(super) struct Scale {
    pub(super) xyb: Planes,
    pub(super) mean: Planes,
    pub(super) square: Planes,
}

pub(super) struct Reference {
    pub(super) input: [Vec<u8>; 3],
    pub(super) scales: Vec<Scale>,
}

/// One cache per encode, shared across passes. Dimensions are fixed by
/// the Y4M header. Never key by frame number or by a lossy fingerprint.
#[derive(Default)]
pub(crate) struct ScoreCache {
    pub(super) state: Mutex<References>,
}

#[derive(Default)]
pub(super) struct References {
    pub(super) entries: Vec<Arc<Reference>>,
    pub(super) previous_miss: Option<[Vec<u8>; 3]>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_pair_level(
    w: usize,
    h: usize,
    total_scales: usize,
    level: usize,
    blur: &mut BlurEngine,
    x: &mut Planes,
    y: &mut Planes,
    mx: &mut Planes,
    my: &mut Planes,
    xy: &mut Planes,
    result: &mut Msssim,
) {
    let needs = scale_needs(total_scales, level);
    let mean_mask = needs.map(ChannelNeeds::mean);
    let ssim_mask = needs.map(|n| n.ssim);

    blur.shrink_to(w, h);
    blur.blur_planes_into(x, mx, mean_mask);
    blur.blur_planes_into(y, my, mean_mask);
    let avg_edgediff = edge_diff_map(w, h, x, mx, y, my, needs);

    for c in 0..3 {
        if ssim_mask[c] {
            for ((u, v), uv) in x[c].iter_mut().zip(&mut y[c]).zip(&mut xy[c]) {
                *uv = *u * *v;
                *u *= *u;
                *v *= *v;
            }
        }
    }
    blur.blur_planes_in_place(x, ssim_mask);
    blur.blur_planes_in_place(y, ssim_mask);
    blur.blur_planes_in_place(xy, ssim_mask);

    result.scales.push(MsssimScale {
        avg_ssim: ssim_map(w, h, mx, my, x, y, xy, needs),
        avg_edgediff,
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn score_against_reference_level(
    w: usize,
    h: usize,
    total_scales: usize,
    level: usize,
    first: &Scale,
    blur: &mut BlurEngine,
    xyb: &mut Planes,
    mean: &mut Planes,
    square: &mut Planes,
    result: &mut Msssim,
) {
    let needs = scale_needs(total_scales, level);
    let mean_mask = needs.map(ChannelNeeds::mean);
    let ssim_mask = needs.map(|n| n.ssim);

    blur.shrink_to(w, h);
    blur.blur_planes_into(xyb, mean, mean_mask);
    let avg_edgediff = edge_diff_map(w, h, &first.xyb, &first.mean, xyb, mean, needs);

    for c in 0..3 {
        if ssim_mask[c] {
            for ((&f, u), sq) in first.xyb[c]
                .iter()
                .zip(&mut xyb[c])
                .zip(&mut square[c])
            {
                let v = *u;
                *sq = v * v;
                *u = f * v;
            }
        }
    }
    blur.blur_planes_in_place(square, ssim_mask);
    blur.blur_planes_in_place(xyb, ssim_mask);

    result.scales.push(MsssimScale {
        avg_ssim: ssim_map(
            w,
            h,
            &first.mean,
            mean,
            &first.square,
            square,
            xyb,
            needs,
        ),
        avg_edgediff,
    });
}

/// Camera frames rarely repeat. Keep only the next (quarter-size) linear
/// image while processing a scale, then recycle XYB storage for the moments.
/// Blur treats all three planes independently, including the cross product.
pub(in crate::heic) fn score_pair(src: Rgb, rec: Rgb) -> Option<f64> {
    let mut a = Some(rgb_to_linear(src)?);
    let mut b = Some(rgb_to_linear(rec)?);
    let (w0, h0) = {
        let la = a.as_ref()?;
        let lb = b.as_ref()?;
        let (w, h) = (la.width(), la.height());
        if (w, h) != (lb.width(), lb.height()) || w < 8 || h < 8 {
            return None;
        }
        (w, h)
    };
    let total_scales = num_scales(w0, h0);
    let mut blur = BlurEngine::new(w0, h0);
    let mut x: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut y: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut mx: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut my: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut xy: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });
    let mut result = Msssim::default();

    for level in 0..total_scales {
        let cur_a = a.take()?;
        let cur_b = b.take()?;
        let (w, h) = (cur_a.width(), cur_a.height());
        let len = w * h;
        let more = level + 1 < total_scales;

        for p in &mut x {
            p.truncate(len);
        }
        for p in &mut y {
            p.truncate(len);
        }
        for p in &mut mx {
            p.truncate(len);
        }
        for p in &mut my {
            p.truncate(len);
        }
        for p in &mut xy {
            p.truncate(len);
        }

        linear_to_positive_planar_xyb(&cur_a, &mut x);
        let next_a = more.then(|| downscale_by_2(&cur_a));
        drop(cur_a);

        linear_to_positive_planar_xyb(&cur_b, &mut y);
        let next_b = more.then(|| downscale_by_2(&cur_b));
        drop(cur_b);

        score_pair_level(
            w,
            h,
            total_scales,
            level,
            &mut blur,
            &mut x,
            &mut y,
            &mut mx,
            &mut my,
            &mut xy,
            &mut result,
        );

        let (Some(na), Some(nb)) = (next_a, next_b) else {
            break;
        };
        a = Some(na);
        b = Some(nb);
    }
    Some(result.score())
}

/// GPU-accelerated SSIMULACRA2 scoring via Apple Metal compute shaders.
/// Returns `None` if Metal is unavailable or dimensions are invalid, allowing
/// callers to fall back transparently to CPU `score_yuv420_pair`.
pub(in crate::heic) fn score_yuv420_pair_metal(
    src: Yuv420Frame<'_>,
    rec: Yuv420Frame<'_>,
) -> Option<f64> {
    if !src.is_valid()
        || !rec.is_valid()
        || src.width != rec.width
        || src.height != rec.height
    {
        return None;
    }
    let consts = fast_gaussian_consts()?;
    let total_scales = num_scales(src.width, src.height);
    if total_scales == 0 {
        return Some(Msssim::default().score());
    }
    let mut needs = [0u8; 18];
    for level in 0..total_scales {
        let sn = scale_needs(total_scales, level);
        for c in 0..3 {
            let mut mask = 0u8;
            if sn[c].edge {
                mask |= 1;
            }
            if sn[c].ssim {
                mask |= 2;
            }
            needs[level * 3 + c] = mask;
        }
    }
    let gauss9 = [
        consts.mul_in[0],
        consts.mul_in[1],
        consts.mul_in[2],
        consts.mul_prev[0],
        consts.mul_prev[1],
        consts.mul_prev[2],
        consts.vert_mul_prev[0],
        consts.vert_mul_prev[1],
        consts.vert_mul_prev[2],
    ];
    let absorb = -cbrtf_fast_scalar(K_B0);
    let (out_ssim, out_edge) = crate::heic::metal::ssimulacra2_yuv420_scales(
        src,
        rec,
        total_scales,
        &needs,
        &gauss9,
        absorb,
    )?;
    let mut result = Msssim {
        scales: Vec::with_capacity(total_scales),
    };
    for level in 0..total_scales {
        result.scales.push(MsssimScale {
            avg_ssim: out_ssim[level],
            avg_edgediff: out_edge[level],
        });
    }
    Some(result.score())
}

/// Zero-copy fused BT.709 limited-range YUV420 -> SSIMULACRA2 scoring.
/// Streams Scale 0 directly from YUV420 into positive planar XYB + quarter-size
/// Scale-1 LinearRgb without allocating either full-resolution `Rgb`/`LinearRgb` buffer.
pub(in crate::heic) fn score_yuv420_pair(src: Yuv420Frame<'_>, rec: Yuv420Frame<'_>) -> Option<f64> {
    if !src.is_valid()
        || !rec.is_valid()
        || src.width != rec.width
        || src.height != rec.height
    {
        return None;
    }
    if !yuv420_fused_matches_reference() {
        return score_pair(
            yuv420_to_rgb_reference(src)?,
            yuv420_to_rgb_reference(rec)?,
        );
    }

    let (w0, h0) = (src.width, src.height);
    let total_scales = num_scales(w0, h0);
    if total_scales == 0 {
        return Some(Msssim::default().score());
    }
    let mut blur = BlurEngine::new(w0, h0);
    let mut x: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut y: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut mx: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut my: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut xy: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });
    let mut result = Msssim::default();

    let more0 = total_scales > 1;
    let mut row0_sum: [Vec<f32>; 3] = Default::default();
    let mut a = yuv420_to_scale0_xyb_and_next_fast(src, &mut x, more0, &mut row0_sum)?;
    let mut b = yuv420_to_scale0_xyb_and_next_fast(rec, &mut y, more0, &mut row0_sum)?;
    drop(row0_sum);

    score_pair_level(
        w0,
        h0,
        total_scales,
        0,
        &mut blur,
        &mut x,
        &mut y,
        &mut mx,
        &mut my,
        &mut xy,
        &mut result,
    );

    for level in 1..total_scales {
        let cur_a = a.take()?;
        let cur_b = b.take()?;
        let (w, h) = (cur_a.width(), cur_a.height());
        let len = w * h;
        let more = level + 1 < total_scales;

        for p in &mut x {
            p.truncate(len);
        }
        for p in &mut y {
            p.truncate(len);
        }
        for p in &mut mx {
            p.truncate(len);
        }
        for p in &mut my {
            p.truncate(len);
        }
        for p in &mut xy {
            p.truncate(len);
        }

        linear_to_positive_planar_xyb(&cur_a, &mut x);
        let next_a = more.then(|| downscale_by_2(&cur_a));
        drop(cur_a);

        linear_to_positive_planar_xyb(&cur_b, &mut y);
        let next_b = more.then(|| downscale_by_2(&cur_b));
        drop(cur_b);

        score_pair_level(
            w,
            h,
            total_scales,
            level,
            &mut blur,
            &mut x,
            &mut y,
            &mut mx,
            &mut my,
            &mut xy,
            &mut result,
        );

        let (Some(na), Some(nb)) = (next_a, next_b) else {
            break;
        };
        a = Some(na);
        b = Some(nb);
    }
    Some(result.score())
}

impl ScoreCache {
    pub(crate) fn score(
        &self,
        src: [&[u8]; 3],
        rgb: impl FnOnce() -> Option<Rgb>,
        rec: Rgb,
    ) -> Option<f64> {
        // A 720p source fits one six-scale reference. Keep an extra
        // source only to detect a transition from scrolling to a hold.
        const BUDGET: usize = 48 << 20;
        let (mut w, mut h) = (rec.width(), rec.height());
        let raw = src.iter().map(|p| p.len()).sum::<usize>();
        let mut bytes = raw;
        for level in 0..NUM_SCALES {
            if w < 8 || h < 8 {
                break;
            }
            if level > 0 {
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            bytes += w * h * 36;
        }
        let limit = (BUDGET / bytes).min(8);
        let same = |planes: &[Vec<u8>; 3]| (0..3).all(|c| planes[c] == src[c]);
        // Never wait on another scoring task from a Rayon worker.
        let Ok(mut state) = self.state.try_lock() else {
            return score_pair(rgb()?, rec);
        };
        let reference = if let Some(entry) = state.entries.iter().find(|e| same(&e.input)) {
            entry.clone()
        } else {
            if limit == 1 && bytes + raw <= BUDGET && state.entries.len() == 1 {
                if state.previous_miss.as_ref().is_some_and(same)
                    && Arc::strong_count(&state.entries[0]) == 1
                {
                    state.entries.clear();
                    state.previous_miss = None;
                } else {
                    let last = state.previous_miss.get_or_insert_with(Default::default);
                    for (dst, plane) in last.iter_mut().zip(src) {
                        dst.clear();
                        dst.extend_from_slice(plane);
                    }
                }
            }
            if state.entries.len() >= limit {
                drop(state);
                return score_pair(rgb()?, rec);
            }
            let linear = rgb_to_linear(rgb()?)?;
            let scales = build_reference_scales(linear);
            let entry = Arc::new(Reference {
                input: src.map(<[u8]>::to_vec),
                scales,
            });
            state.entries.push(entry.clone());
            entry
        };
        drop(state);

        let mut linear = rgb_to_linear(rec)?;
        let (w0, h0) = (linear.width(), linear.height());
        let total_scales = num_scales(w0, h0);
        let mut result = Msssim::default();
        if total_scales == 0 {
            return Some(result.score());
        }
        let mut blur = BlurEngine::new(w0, h0);
        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut mean: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut square: Planes = std::array::from_fn(|c| {
            let cap = if blur.is_fast() {
                max_channel_len(w0, h0, total_scales, c, true)
            } else {
                w0 * h0
            };
            vec![0.0f32; cap]
        });

        for level in 0..total_scales {
            let (w, h) = (linear.width(), linear.height());
            let len = w * h;
            let more = level + 1 < total_scales;

            for p in &mut xyb {
                p.truncate(len);
            }
            for p in &mut mean {
                p.truncate(len);
            }
            for p in &mut square {
                p.truncate(len);
            }

            linear_to_positive_planar_xyb(&linear, &mut xyb);
            let next = more.then(|| downscale_by_2(&linear));

            score_against_reference_level(
                w,
                h,
                total_scales,
                level,
                &reference.scales[level],
                &mut blur,
                &mut xyb,
                &mut mean,
                &mut square,
                &mut result,
            );

            let Some(next_linear) = next else {
                break;
            };
            linear = next_linear;
        }
        Some(result.score())
    }

    pub(in crate::heic) fn score_yuv420(
        &self,
        src: Yuv420Frame<'_>,
        rec: Yuv420Frame<'_>,
    ) -> Option<f64> {
        if !src.is_valid()
            || !rec.is_valid()
            || src.width != rec.width
            || src.height != rec.height
        {
            return None;
        }
        if !yuv420_fused_matches_reference() {
            return self.score(
                src.planes,
                || yuv420_to_rgb_reference(src),
                yuv420_to_rgb_reference(rec)?,
            );
        }
        // A 720p source fits one six-scale reference. Keep an extra
        // source only to detect a transition from scrolling to a hold.
        const BUDGET: usize = 48 << 20;
        let (mut w, mut h) = (rec.width, rec.height);
        let raw = src.planes.iter().map(|p| p.len()).sum::<usize>();
        let mut bytes = raw;
        for level in 0..NUM_SCALES {
            if w < 8 || h < 8 {
                break;
            }
            if level > 0 {
                w = w.div_ceil(2);
                h = h.div_ceil(2);
            }
            bytes += w * h * 36;
        }
        let limit = (BUDGET / bytes).min(8);
        let same = |planes: &[Vec<u8>; 3]| (0..3).all(|c| planes[c] == src.planes[c]);
        // Never wait on another scoring task from a Rayon worker.
        let Ok(mut state) = self.state.try_lock() else {
            return score_yuv420_pair(src, rec);
        };
        let reference = if let Some(entry) = state.entries.iter().find(|e| same(&e.input)) {
            entry.clone()
        } else {
            if limit == 1 && bytes + raw <= BUDGET && state.entries.len() == 1 {
                if state.previous_miss.as_ref().is_some_and(same)
                    && Arc::strong_count(&state.entries[0]) == 1
                {
                    state.entries.clear();
                    state.previous_miss = None;
                } else {
                    let last = state.previous_miss.get_or_insert_with(Default::default);
                    for (dst, plane) in last.iter_mut().zip(src.planes) {
                        dst.clear();
                        dst.extend_from_slice(plane);
                    }
                }
            }
            if state.entries.len() >= limit {
                drop(state);
                return score_yuv420_pair(src, rec);
            }
            let scales = build_reference_scales_from_yuv420(src)?;
            let entry = Arc::new(Reference {
                input: src.planes.map(<[u8]>::to_vec),
                scales,
            });
            state.entries.push(entry.clone());
            entry
        };
        drop(state);

        let (w0, h0) = (rec.width, rec.height);
        let total_scales = num_scales(w0, h0);
        let mut result = Msssim::default();
        if total_scales == 0 {
            return Some(result.score());
        }
        let mut blur = BlurEngine::new(w0, h0);
        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut mean: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
        let mut square: Planes = std::array::from_fn(|c| {
            let cap = if blur.is_fast() {
                max_channel_len(w0, h0, total_scales, c, true)
            } else {
                w0 * h0
            };
            vec![0.0f32; cap]
        });

        let more0 = total_scales > 1;
        let mut row0_sum: [Vec<f32>; 3] = Default::default();
        let mut next = yuv420_to_scale0_xyb_and_next_fast(rec, &mut xyb, more0, &mut row0_sum)?;
        drop(row0_sum);

        score_against_reference_level(
            w0,
            h0,
            total_scales,
            0,
            &reference.scales[0],
            &mut blur,
            &mut xyb,
            &mut mean,
            &mut square,
            &mut result,
        );

        for level in 1..total_scales {
            let linear = next.take()?;
            let (w, h) = (linear.width(), linear.height());
            let len = w * h;
            let more = level + 1 < total_scales;

            for p in &mut xyb {
                p.truncate(len);
            }
            for p in &mut mean {
                p.truncate(len);
            }
            for p in &mut square {
                p.truncate(len);
            }

            linear_to_positive_planar_xyb(&linear, &mut xyb);
            next = more.then(|| downscale_by_2(&linear));
            drop(linear);

            score_against_reference_level(
                w,
                h,
                total_scales,
                level,
                &reference.scales[level],
                &mut blur,
                &mut xyb,
                &mut mean,
                &mut square,
                &mut result,
            );
        }
        Some(result.score())
    }
}

pub(super) fn build_reference_scales(mut linear: LinearRgb) -> Vec<Scale> {
    let (w0, h0) = (linear.width(), linear.height());
    let total_scales = num_scales(w0, h0);
    let mut scales = Vec::with_capacity(total_scales);
    if total_scales == 0 {
        return scales;
    }
    let mut blur = BlurEngine::new(w0, h0);
    let mut mul: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });

    for level in 0..total_scales {
        let (w, h) = (linear.width(), linear.height());
        let len = w * h;
        let more = level + 1 < total_scales;
        for plane in &mut mul {
            plane.truncate(len);
        }
        blur.shrink_to(w, h);

        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; len]);
        linear_to_positive_planar_xyb(&linear, &mut xyb);
        let next = more.then(|| downscale_by_2(&linear));

        let needs = scale_needs(total_scales, level);
        let mean_mask = needs.map(ChannelNeeds::mean);
        let ssim_mask = needs.map(|n| n.ssim);

        for c in 0..3 {
            if ssim_mask[c] {
                for (&p, o) in xyb[c].iter().zip(&mut mul[c]) {
                    *o = p * p;
                }
            }
        }
        let square = blur.blur_planes_alloc(&mul, ssim_mask);
        let mean = blur.blur_planes_alloc(&xyb, mean_mask);
        scales.push(Scale { xyb, mean, square });

        let Some(next_linear) = next else {
            break;
        };
        linear = next_linear;
    }
    scales
}

pub(super) fn build_reference_scales_from_yuv420(src: Yuv420Frame<'_>) -> Option<Vec<Scale>> {
    let (w0, h0) = (src.width, src.height);
    let total_scales = num_scales(w0, h0);
    let mut scales = Vec::with_capacity(total_scales);
    if total_scales == 0 {
        return Some(scales);
    }
    let mut blur = BlurEngine::new(w0, h0);
    let mut mul: Planes = std::array::from_fn(|c| {
        let cap = if blur.is_fast() {
            max_channel_len(w0, h0, total_scales, c, true)
        } else {
            w0 * h0
        };
        vec![0.0f32; cap]
    });

    let more0 = total_scales > 1;
    let mut xyb0: Planes = std::array::from_fn(|_| vec![0.0f32; w0 * h0]);
    let mut row0_sum: [Vec<f32>; 3] = Default::default();
    let mut next = yuv420_to_scale0_xyb_and_next_fast(src, &mut xyb0, more0, &mut row0_sum)?;
    drop(row0_sum);

    let needs0 = scale_needs(total_scales, 0);
    let mean_mask0 = needs0.map(ChannelNeeds::mean);
    let ssim_mask0 = needs0.map(|n| n.ssim);
    for c in 0..3 {
        if ssim_mask0[c] {
            for (&p, o) in xyb0[c].iter().zip(&mut mul[c]) {
                *o = p * p;
            }
        }
    }
    let square0 = blur.blur_planes_alloc(&mul, ssim_mask0);
    let mean0 = blur.blur_planes_alloc(&xyb0, mean_mask0);
    scales.push(Scale {
        xyb: xyb0,
        mean: mean0,
        square: square0,
    });

    for level in 1..total_scales {
        let linear = next.take()?;
        let (w, h) = (linear.width(), linear.height());
        let len = w * h;
        let more = level + 1 < total_scales;
        for plane in &mut mul {
            plane.truncate(len);
        }
        blur.shrink_to(w, h);

        let mut xyb: Planes = std::array::from_fn(|_| vec![0.0f32; len]);
        linear_to_positive_planar_xyb(&linear, &mut xyb);
        next = more.then(|| downscale_by_2(&linear));
        drop(linear);

        let needs = scale_needs(total_scales, level);
        let mean_mask = needs.map(ChannelNeeds::mean);
        let ssim_mask = needs.map(|n| n.ssim);

        for c in 0..3 {
            if ssim_mask[c] {
                for (&p, o) in xyb[c].iter().zip(&mut mul[c]) {
                    *o = p * p;
                }
            }
        }
        let square = blur.blur_planes_alloc(&mul, ssim_mask);
        let mean = blur.blur_planes_alloc(&xyb, mean_mask);
        scales.push(Scale { xyb, mean, square });
    }
    Some(scales)
}

// ============================================================================
// Bit-exact sRGB EOTF (Rgb -> LinearRgb)
// ============================================================================

pub(super) const SRGB_ALPHA: f32 = 1.055_010_7;
pub(super) const SRGB_BETA: f32 = 0.003_041_282_5;
pub(super) const SRGB_THRESH: f32 = 12.92 * SRGB_BETA;
pub(super) const SRGB_ALPHA_MINUS_1: f32 = SRGB_ALPHA - 1.0;

#[inline(always)]
pub(super) fn yuvxyb_mul_add_f32(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
pub(super) fn yuvxyb_poly5_scalar(x: f32, c0: f32, c1: f32, c2: f32, c3: f32, c4: f32, c5: f32) -> f32 {
    let p = yuvxyb_mul_add_f32(x, c5, c4);
    let p = yuvxyb_mul_add_f32(x, p, c3);
    let p = yuvxyb_mul_add_f32(x, p, c2);
    let p = yuvxyb_mul_add_f32(x, p, c1);
    yuvxyb_mul_add_f32(x, p, c0)
}

#[inline(always)]
pub(super) fn yuvxyb_powf_fast_scalar(x: f32, y: f32) -> f32 {
    // Matches yuvxyb_math::powf (default `fastmath` feature).
    let x_bits = x.to_bits() as i32;
    let exp = (((x_bits & 0x7F80_0000_i32) >> 23_i32) - 127_i32) as f32;
    let mant = f32::from_bits(((x_bits & 0x007F_FFFF_i32) | 0x3F80_0000_i32) as u32);
    let log2_poly = yuvxyb_poly5_scalar(
        mant,
        3.115_79,
        -3.324_199,
        2.598_845_2,
        -1.231_530_3,
        3.182_133_7E-1,
        -3.443_600_6E-2,
    );
    let z = (log2_poly * (mant - 1.0) + exp) * y;
    let z = z.clamp(-126.99999, 129.0);
    // SAFETY: `z` is clamped to `[-126.99999, 129.0]`, so `z - 0.5` is in `[-127.49999, 128.5]`.
    let ipart: i32 = unsafe { (z - 0.5).to_int_unchecked() };
    let fpart = z - ipart as f32;
    let expi = f32::from_bits(((ipart + 127_i32) << 23_i32) as u32);
    let expf = yuvxyb_poly5_scalar(
        fpart,
        9.999_999_4E-1,
        6.931_531E-1,
        2.401_536_1E-1,
        5.582_631_8E-2,
        8.989_34E-3,
        1.877_576_7E-3,
    );
    expi * expf
}

#[inline(always)]
pub(super) fn srgb_eotf_scalar(x: f32) -> f32 {
    let x = x.max(0.0);
    if x < SRGB_THRESH {
        x / 12.92
    } else {
        yuvxyb_powf_fast_scalar((x + SRGB_ALPHA_MINUS_1) / SRGB_ALPHA, 2.4)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unused_unsafe)]
pub(super) unsafe fn neon_poly5_no_fma(
    x: std::arch::aarch64::float32x4_t,
    c0: std::arch::aarch64::float32x4_t,
    c1: std::arch::aarch64::float32x4_t,
    c2: std::arch::aarch64::float32x4_t,
    c3: std::arch::aarch64::float32x4_t,
    c4: std::arch::aarch64::float32x4_t,
    c5: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::{vaddq_f32, vmulq_f32};
    unsafe {
        // yuvxyb_math::multiply_add uses separate `a * b + c` on aarch64
        // (because `cfg!(target_feature = "fma")` is x86-only).
        let p = vaddq_f32(vmulq_f32(x, c5), c4);
        let p = vaddq_f32(vmulq_f32(x, p), c3);
        let p = vaddq_f32(vmulq_f32(x, p), c2);
        let p = vaddq_f32(vmulq_f32(x, p), c1);
        vaddq_f32(vmulq_f32(x, p), c0)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
pub(super) fn srgb_eotf_neon(flat: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = flat.len();
    let ptr = flat.as_mut_ptr();
    let mut i = 0usize;

    // SAFETY: NEON is always available on aarch64; all pointer accesses stay within `0..len`.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let thresh = vdupq_n_f32(SRGB_THRESH);
        let c12_92 = vdupq_n_f32(12.92);
        let alpha_m1 = vdupq_n_f32(SRGB_ALPHA_MINUS_1);
        let alpha = vdupq_n_f32(SRGB_ALPHA);
        let c2_4 = vdupq_n_f32(2.4);
        let cmin = vdupq_n_f32(-126.99999);
        let cmax = vdupq_n_f32(129.0);
        let mantmask = vdupq_n_u32(0x007F_FFFF_u32);
        let one_bits = vdupq_n_u32(0x3F80_0000_u32);
        let c127 = vdupq_n_s32(127_i32);

        let l0 = vdupq_n_f32(3.115_79);
        let l1 = vdupq_n_f32(-3.324_199);
        let l2 = vdupq_n_f32(2.598_845_2);
        let l3 = vdupq_n_f32(-1.231_530_3);
        let l4 = vdupq_n_f32(3.182_133_7E-1);
        let l5 = vdupq_n_f32(-3.443_600_6E-2);

        let e0 = vdupq_n_f32(9.999_999_4E-1);
        let e1 = vdupq_n_f32(6.931_531E-1);
        let e2 = vdupq_n_f32(2.401_536_1E-1);
        let e3 = vdupq_n_f32(5.582_631_8E-2);
        let e4 = vdupq_n_f32(8.989_34E-3);
        let e5 = vdupq_n_f32(1.877_576_7E-3);

        macro_rules! eval_x4 {
            ($v:expr) => {{
                let x = vmaxnmq_f32($v, zero);
                let lin = vdivq_f32(x, c12_92);
                let base = vdivq_f32(vaddq_f32(x, alpha_m1), alpha);
                // `x >= 0.0` and `alpha_m1 > 0.0`, so `base > 0.0` and bit 31 is always 0.
                let x_bits = vreinterpretq_u32_f32(base);
                let exp = vcvtq_f32_s32(vsubq_s32(
                    vreinterpretq_s32_u32(vshrq_n_u32::<23>(x_bits)),
                    c127,
                ));
                let mant = vreinterpretq_f32_u32(vbslq_u32(mantmask, x_bits, one_bits));
                let lp = neon_poly5_no_fma(mant, l0, l1, l2, l3, l4, l5);
                let z = vmulq_f32(vaddq_f32(vmulq_f32(lp, vsubq_f32(mant, one)), exp), c2_4);
                let z = vminnmq_f32(vmaxnmq_f32(z, cmin), cmax);
                let ipart = vcvtq_s32_f32(vsubq_f32(z, half));
                let fpart = vsubq_f32(z, vcvtq_f32_s32(ipart));
                let expi = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ipart, c127)));
                let expf = neon_poly5_no_fma(fpart, e0, e1, e2, e3, e4, e5);
                let pw = vmulq_f32(expi, expf);
                vbslq_f32(vcltq_f32(x, thresh), lin, pw)
            }};
        }

        while i + 8 <= len {
            let v0 = vld1q_f32(ptr.add(i));
            let v1 = vld1q_f32(ptr.add(i + 4));
            let o0 = eval_x4!(v0);
            let o1 = eval_x4!(v1);
            vst1q_f32(ptr.add(i), o0);
            vst1q_f32(ptr.add(i + 4), o1);
            i += 8;
        }
        if i + 4 <= len {
            let v0 = vld1q_f32(ptr.add(i));
            let o0 = eval_x4!(v0);
            vst1q_f32(ptr.add(i), o0);
            i += 4;
        }
    }

    while i < len {
        flat[i] = srgb_eotf_scalar(flat[i]);
        i += 1;
    }
}

pub(super) fn srgb_eotf_inplace(data: &mut [[f32; 3]]) {
    // SAFETY: `[f32; 3]` has the same alignment as `f32` and contiguous layout of 3 `f32`s.
    let flat = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<f32>(), data.len() * 3)
    };
    #[cfg(target_arch = "aarch64")]
    {
        srgb_eotf_neon(flat);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in flat {
            *v = srgb_eotf_scalar(*v);
        }
    }
}

pub(super) fn srgb_eotf_matches_upstream() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(|| {
        let probe: Vec<[f32; 3]> = vec![
            [0.0, -0.0, -0.1],
            [0.001, 0.01, 0.039],
            [0.039_28, 0.039_29, 0.04],
            [0.1, 0.25, 0.5],
            [0.73, 0.99, 1.0],
            [1.0 / 255.0, 10.0 / 255.0, 128.0 / 255.0],
        ];
        let Ok(rgb) = Rgb::new(
            probe.clone(),
            probe.len(),
            1,
            TransferCharacteristic::SRGB,
            ColorPrimaries::BT709,
        ) else {
            return false;
        };
        let Ok(expected) = LinearRgb::try_from(rgb) else {
            return false;
        };
        let mut actual = probe;
        srgb_eotf_inplace(&mut actual);
        expected
            .data()
            .iter()
            .zip(actual.iter())
            .all(|(e, a)| (0..3).all(|c| e[c].to_bits() == a[c].to_bits()))
    })
}

pub(super) fn rgb_to_linear(rgb: Rgb) -> Option<LinearRgb> {
    if rgb.transfer() == TransferCharacteristic::SRGB
        && rgb.primaries() == ColorPrimaries::BT709
        && srgb_eotf_matches_upstream()
    {
        let width = rgb.width();
        let height = rgb.height();
        let mut data = rgb.into_data();
        srgb_eotf_inplace(&mut data);
        LinearRgb::new(data, width, height).ok()
    } else {
        LinearRgb::try_from(rgb).ok()
    }
}

// ============================================================================
// Bit-exact fused LinearRgb -> positive planar XYB
// ============================================================================

pub(super) const K_M02: f32 = 0.078f32;
pub(super) const K_M00: f32 = 0.30f32;
pub(super) const K_M01: f32 = 1.0f32 - K_M02 - K_M00;

pub(super) const K_M12: f32 = 0.078f32;
pub(super) const K_M10: f32 = 0.23f32;
pub(super) const K_M11: f32 = 1.0f32 - K_M12 - K_M10;

pub(super) const K_M20: f32 = 0.243_422_69_f32;
pub(super) const K_M21: f32 = 0.204_767_45_f32;
pub(super) const K_M22: f32 = 1.0f32 - K_M20 - K_M21;

pub(super) const K_B0: f32 = 0.003_793_073_4_f32;

#[inline(always)]
pub(super) fn cbrtf_init_approx(x: f32) -> f32 {
    // Matches yuvxyb_math::cbrtf (default `fastmath` feature, FreeBSD s_cbrtf.c).
    pub(super) const B1: u32 = 709_958_130;
    let ui = x.to_bits();
    let hx = (ui & 0x7FFF_FFFF) / 3 + B1;
    f32::from_bits((ui & 0x8000_0000) | hx)
}

#[inline(always)]
pub(super) fn cbrtf_fast_scalar(x: f32) -> f32 {
    let mut t = f64::from(cbrtf_init_approx(x));
    let xf = f64::from(x);
    let mut r = t * t * t;
    t = t * (xf + xf + r) / (xf + r + r);
    r = t * t * t;
    t = t * (xf + xf + r) / (xf + r + r);
    t as f32
}

#[inline(always)]
pub(super) fn linear_pixel_to_positive_xyb_scalar(rgb: [f32; 3], absorb: f32) -> [f32; 3] {
    let mut m0 = K_M00.mul_add(rgb[0], K_M01.mul_add(rgb[1], K_M02.mul_add(rgb[2], K_B0)));
    let mut m1 = K_M10.mul_add(rgb[0], K_M11.mul_add(rgb[1], K_M12.mul_add(rgb[2], K_B0)));
    let mut m2 = K_M20.mul_add(rgb[0], K_M21.mul_add(rgb[1], K_M22.mul_add(rgb[2], K_B0)));
    if m0 < 0.0 {
        m0 = 0.0;
    }
    if m1 < 0.0 {
        m1 = 0.0;
    }
    if m2 < 0.0 {
        m2 = 0.0;
    }
    m0 = cbrtf_fast_scalar(m0) + absorb;
    m1 = cbrtf_fast_scalar(m1) + absorb;
    m2 = cbrtf_fast_scalar(m2) + absorb;

    let x = 0.5f32 * (m0 - m1);
    let y = 0.5f32 * (m0 + m1);
    let b = m2;
    [x.mul_add(14.0, 0.42), y + 0.01, (b - y) + 0.55]
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unused_unsafe)]
pub(super) unsafe fn cbrtf_init_approx_x4_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let ui = vreinterpretq_u32_f32(x);
        let abs_ui = vreinterpretq_s32_u32(vandq_u32(ui, vdupq_n_u32(0x7FFF_FFFF)));
        // `0x2AAA_AAAB == (2^31 + 1) / 3`. For all `0 <= n <= 0x7FFF_FFFF`,
        // `SQDMULH(n, 0x2AAA_AAAB) == floor(2 * n * 0x2AAA_AAAB / 2^32) == n / 3` bit-exact.
        let q = vreinterpretq_u32_s32(vqdmulhq_s32(abs_ui, vdupq_n_s32(0x2AAA_AAAB)));
        let hx = vaddq_u32(q, vdupq_n_u32(709_958_130));
        let sign = vandq_u32(ui, vdupq_n_u32(0x8000_0000));
        vreinterpretq_f32_u32(vorrq_u32(sign, hx))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unused_unsafe)]
pub(super) unsafe fn cbrtf_fast_3x4_neon(
    x0: std::arch::aarch64::float32x4_t,
    x1: std::arch::aarch64::float32x4_t,
    x2: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let t0_v = cbrtf_init_approx_x4_neon(x0);
        let t1_v = cbrtf_init_approx_x4_neon(x1);
        let t2_v = cbrtf_init_approx_x4_neon(x2);

        let x0_lo = vcvt_f64_f32(vget_low_f32(x0));
        let x0_hi = vcvt_high_f64_f32(x0);
        let x1_lo = vcvt_f64_f32(vget_low_f32(x1));
        let x1_hi = vcvt_high_f64_f32(x1);
        let x2_lo = vcvt_f64_f32(vget_low_f32(x2));
        let x2_hi = vcvt_high_f64_f32(x2);

        let mut t0_lo = vcvt_f64_f32(vget_low_f32(t0_v));
        let mut t0_hi = vcvt_high_f64_f32(t0_v);
        let mut t1_lo = vcvt_f64_f32(vget_low_f32(t1_v));
        let mut t1_hi = vcvt_high_f64_f32(t1_v);
        let mut t2_lo = vcvt_f64_f32(vget_low_f32(t2_v));
        let mut t2_hi = vcvt_high_f64_f32(t2_v);

        let x0_2_lo = vaddq_f64(x0_lo, x0_lo);
        let x0_2_hi = vaddq_f64(x0_hi, x0_hi);
        let x1_2_lo = vaddq_f64(x1_lo, x1_lo);
        let x1_2_hi = vaddq_f64(x1_hi, x1_hi);
        let x2_2_lo = vaddq_f64(x2_lo, x2_lo);
        let x2_2_hi = vaddq_f64(x2_hi, x2_hi);

        macro_rules! halley_step {
            ($t:expr, $x:expr, $x2:expr) => {{
                let r = vmulq_f64(vmulq_f64($t, $t), $t);
                $t = vdivq_f64(
                    vmulq_f64($t, vaddq_f64($x2, r)),
                    vaddq_f64(vaddq_f64($x, r), r),
                );
            }};
        }

        // Interleave all 6 f64 lanes across 2 Halley iterations to saturate FP dividers.
        halley_step!(t0_lo, x0_lo, x0_2_lo);
        halley_step!(t0_hi, x0_hi, x0_2_hi);
        halley_step!(t1_lo, x1_lo, x1_2_lo);
        halley_step!(t1_hi, x1_hi, x1_2_hi);
        halley_step!(t2_lo, x2_lo, x2_2_lo);
        halley_step!(t2_hi, x2_hi, x2_2_hi);

        halley_step!(t0_lo, x0_lo, x0_2_lo);
        halley_step!(t0_hi, x0_hi, x0_2_hi);
        halley_step!(t1_lo, x1_lo, x1_2_lo);
        halley_step!(t1_hi, x1_hi, x1_2_hi);
        halley_step!(t2_lo, x2_lo, x2_2_lo);
        halley_step!(t2_hi, x2_hi, x2_2_hi);

        (
            vcvt_high_f32_f64(vcvt_f32_f64(t0_lo), t0_hi),
            vcvt_high_f32_f64(vcvt_f32_f64(t1_lo), t1_hi),
            vcvt_high_f32_f64(vcvt_f32_f64(t2_lo), t2_hi),
        )
    }
}

pub(super) fn linear_to_positive_planar_xyb_fast(data: &[[f32; 3]], out: &mut Planes) {
    let len = data.len();
    assert_eq!(out[0].len(), len);
    assert_eq!(out[1].len(), len);
    assert_eq!(out[2].len(), len);
    let absorb = -cbrtf_fast_scalar(K_B0);

    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let src_ptr = data.as_ptr();
        let o0_ptr = out[0].as_mut_ptr();
        let o1_ptr = out[1].as_mut_ptr();
        let o2_ptr = out[2].as_mut_ptr();
        // SAFETY: NEON is always available on aarch64; `i + 4 <= len` ensures 12 `f32`s
        // in `data` and 4 `f32`s in each output plane are in bounds.
        unsafe {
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
            let zero = vdupq_n_f32(0.0);
            let v_absorb = vdupq_n_f32(absorb);
            let half = vdupq_n_f32(0.5);
            let c14 = vdupq_n_f32(14.0);
            let c042 = vdupq_n_f32(0.42);
            let c001 = vdupq_n_f32(0.01);
            let c055 = vdupq_n_f32(0.55);

            while i + 4 <= len {
                let rgb = vld3q_f32(src_ptr.add(i).cast::<f32>());
                let (r, g, b) = (rgb.0, rgb.1, rgb.2);

                let m0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km02, b), km01, g), km00, r);
                let m1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km12, b), km11, g), km10, r);
                let m2 = vfmaq_f32(vfmaq_f32(vfmaq_f32(kb0, km22, b), km21, g), km20, r);

                // Exact match to `if m < 0.0 { m = 0.0; }` (preserving -0.0 semantics).
                let m0 = vbslq_f32(vcltq_f32(m0, zero), zero, m0);
                let m1 = vbslq_f32(vcltq_f32(m1, zero), zero, m1);
                let m2 = vbslq_f32(vcltq_f32(m2, zero), zero, m2);

                let (c0, c1, c2) = cbrtf_fast_3x4_neon(m0, m1, m2);
                let m0 = vaddq_f32(c0, v_absorb);
                let m1 = vaddq_f32(c1, v_absorb);
                let m2 = vaddq_f32(c2, v_absorb);

                let x = vmulq_f32(half, vsubq_f32(m0, m1));
                let y = vmulq_f32(half, vaddq_f32(m0, m1));

                let ox = vfmaq_f32(c042, x, c14);
                let oy = vaddq_f32(y, c001);
                let ob = vaddq_f32(vsubq_f32(m2, y), c055);

                vst1q_f32(o0_ptr.add(i), ox);
                vst1q_f32(o1_ptr.add(i), oy);
                vst1q_f32(o2_ptr.add(i), ob);
                i += 4;
            }
        }
    }

    while i < len {
        let [ox, oy, ob] = linear_pixel_to_positive_xyb_scalar(data[i], absorb);
        out[0][i] = ox;
        out[1][i] = oy;
        out[2][i] = ob;
        i += 1;
    }
}

pub(super) fn xyb_matches_upstream() -> bool {
    static MATCHES: OnceLock<bool> = OnceLock::new();
    *MATCHES.get_or_init(|| {
        let probe: Vec<[f32; 3]> = vec![
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.01, 0.5, 0.99],
            [-0.02, 0.0, 0.2],
            [0.3, 0.6, 0.1],
            [0.85, 0.12, 0.44],
            [0.001, 0.002, 0.003],
            [0.5, 0.5, 0.5],
            [0.21, 0.77, 0.09],
            [0.95, 0.05, 0.65],
        ];
        let Ok(lrgb) = LinearRgb::new(probe.clone(), probe.len(), 1) else {
            return false;
        };
        let mut xyb = Xyb::from(lrgb);
        make_positive_xyb(&mut xyb);
        let expected = xyb_to_planar(&xyb);

        let mut actual: Planes = std::array::from_fn(|_| vec![0.0f32; probe.len()]);
        linear_to_positive_planar_xyb_fast(&probe, &mut actual);
        (0..3).all(|c| {
            expected[c]
                .iter()
                .zip(actual[c].iter())
                .all(|(e, a)| e.to_bits() == a.to_bits())
        })
    })
}

pub(super) fn linear_to_positive_planar_xyb(linear: &LinearRgb, out: &mut Planes) {
    if xyb_matches_upstream() {
        linear_to_positive_planar_xyb_fast(linear.data(), out);
    } else {
        let mut xyb = Xyb::from(linear.clone());
        make_positive_xyb(&mut xyb);
        for (i, pix) in xyb.data().iter().copied().enumerate() {
            out[0][i] = pix[0];
            out[1][i] = pix[1];
            out[2][i] = pix[2];
        }
    }
}

// ============================================================================
// Bit-exact fused YUV420 -> Scale-0 positive planar XYB + Scale-1 LinearRgb
// ============================================================================

// Pre-folded BT.709 limited-range YUV420 -> sRGB constants for 16x-scaled bilinear chroma.
pub(super) const YUV_INV_219: f32 = 1.0 / 219.0;
pub(super) const YUV_CR_R: f32 = 1.5748 / (16.0 * 224.0);
pub(super) const YUV_CB_G: f32 = -0.187324 / (16.0 * 224.0);
pub(super) const YUV_CR_G: f32 = -0.468124 / (16.0 * 224.0);
pub(super) const YUV_CB_B: f32 = 1.8556 / (16.0 * 224.0);

#[inline(always)]
pub(super) fn yuv_y_lut() -> &'static [f32; 256] {
    static Y_LUT: OnceLock<[f32; 256]> = OnceLock::new();
    Y_LUT.get_or_init(|| {
        std::array::from_fn(|i| ((i as f32 - 16.0) * YUV_INV_219).clamp(0.0, 1.0))
    })
}

#[inline(always)]
pub(super) fn yuv_pixel_to_srgb_scalar(yf: f32, cb16: i32, cr16: i32) -> [f32; 3] {
    let cb = cb16 as f32;
    let cr = cr16 as f32;
    [
        (yf + YUV_CR_R * cr).clamp(0.0, 1.0),
        (yf + YUV_CB_G * cb + YUV_CR_G * cr).clamp(0.0, 1.0),
        (yf + YUV_CB_B * cb).clamp(0.0, 1.0),
    ]
}

pub(super) fn yuv420_to_rgb_reference(frame: Yuv420Frame<'_>) -> Option<Rgb> {
    if !frame.is_valid() {
        return None;
    }
    let w = frame.width;
    let h = frame.height;
    let cw = w >> 1;
    let ch = h >> 1;
    let y_lut = yuv_y_lut();
    let mut rgb = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        let y_row = &frame.planes[0][y * frame.y_stride..y * frame.y_stride + w];
        let dst = &mut rgb[y * w..(y + 1) * w];
        let cy0 = (y >> 1).min(ch - 1);
        let cy1 = if y & 1 == 0 {
            cy0.saturating_sub(1)
        } else {
            (cy0 + 1).min(ch - 1)
        };
        let cb0 = &frame.planes[1][cy0 * frame.c_stride..cy0 * frame.c_stride + cw];
        let cb1 = &frame.planes[1][cy1 * frame.c_stride..cy1 * frame.c_stride + cw];
        let cr0 = &frame.planes[2][cy0 * frame.c_stride..cy0 * frame.c_stride + cw];
        let cr1 = &frame.planes[2][cy1 * frame.c_stride..cy1 * frame.c_stride + cw];

        let mut cb_l = 3 * i32::from(cb0[0]) + i32::from(cb1[0]);
        let mut cr_l = 3 * i32::from(cr0[0]) + i32::from(cr1[0]);
        let mut cb_m = cb_l;
        let mut cr_m = cr_l;
        for cx in 0..cw {
            let next_cx = (cx + 1).min(cw - 1);
            let cb_r = 3 * i32::from(cb0[next_cx]) + i32::from(cb1[next_cx]);
            let cr_r = 3 * i32::from(cr0[next_cx]) + i32::from(cr1[next_cx]);
            let x = cx << 1;
            dst[x] = yuv_pixel_to_srgb_scalar(
                y_lut[usize::from(y_row[x])],
                3 * cb_m + cb_l - 2048,
                3 * cr_m + cr_l - 2048,
            );
            if x + 1 < w {
                dst[x + 1] = yuv_pixel_to_srgb_scalar(
                    y_lut[usize::from(y_row[x + 1])],
                    3 * cb_m + cb_r - 2048,
                    3 * cr_m + cr_r - 2048,
                );
            }
            cb_l = cb_m;
            cr_l = cr_m;
            cb_m = cb_r;
            cr_m = cr_r;
        }
    }
    Rgb::new(
        rgb,
        w,
        h,
        TransferCharacteristic::SRGB,
        ColorPrimaries::BT709,
    )
    .ok()
}

