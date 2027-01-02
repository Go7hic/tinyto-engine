use super::SaoStatistics;
use std::arch::aarch64::*;

#[inline(always)]
unsafe fn load_source_8<T: Copy + Into<i32>>(src: *const T) -> int16x8_t {
    unsafe {
        let vals = [
            (*src).into() as i16,
            (*src.add(1)).into() as i16,
            (*src.add(2)).into() as i16,
            (*src.add(3)).into() as i16,
            (*src.add(4)).into() as i16,
            (*src.add(5)).into() as i16,
            (*src.add(6)).into() as i16,
            (*src.add(7)).into() as i16,
        ];
        vld1q_s16(vals.as_ptr())
    }
}

#[inline(always)]
unsafe fn pack_i16x16_to_u8(lo: int16x8_t, hi: int16x8_t) -> uint8x16_t {
    unsafe {
        #[cfg(target_endian = "little")]
        {
            vuzp1q_u8(vreinterpretq_u8_s16(lo), vreinterpretq_u8_s16(hi))
        }
        #[cfg(not(target_endian = "little"))]
        {
            vcombine_u8(
                vmovn_u16(vreinterpretq_u16_s16(lo)),
                vmovn_u16(vreinterpretq_u16_s16(hi)),
            )
        }
    }
}

#[inline(always)]
unsafe fn pack_recon_row(dst: *mut u8, src: *const i16, len: usize) {
    unsafe {
        let mut col = 0;
        while col + 16 <= len {
            let lo = vld1q_s16(src.add(col));
            let hi = vld1q_s16(src.add(col + 8));
            vst1q_u8(dst.add(col), pack_i16x16_to_u8(lo, hi));
            col += 16;
        }
        if col + 8 <= len {
            let lo = vld1q_s16(src.add(col));
            vst1_u8(dst.add(col), vmovn_u16(vreinterpretq_u16_s16(lo)));
            col += 8;
        }
        while col < len {
            *dst.add(col) = *src.add(col) as u8;
            col += 1;
        }
    }
}

fn accumulate_bands_only<T: Copy + Into<i32>>(
    source: &[T],
    src_width: usize,
    reconstructed: &[i16],
    stride: usize,
    [x, y]: [usize; 2],
    width: usize,
    height: usize,
    stats: &mut SaoStatistics,
) {
    let w = width - x;
    let mut count0 = [0u32; 32];
    let mut error0 = [0i32; 32];
    let mut count1 = [0u32; 32];
    let mut error1 = [0i32; 32];
    for row in y..height {
        let src_row = &source[row * src_width + x..row * src_width + width];
        let pix_row = &reconstructed[row * stride + x..row * stride + width];
        let mut col = 0;
        unsafe {
            let src_ptr = src_row.as_ptr();
            let pix_ptr = pix_row.as_ptr();
            while col + 16 <= w {
                let s_lo = vld1q_s16(pix_ptr.add(col));
                let s_hi = vld1q_s16(pix_ptr.add(col + 8));
                let s_u8 = pack_i16x16_to_u8(s_lo, s_hi);
                let o_lo = load_source_8(src_ptr.add(col));
                let o_hi = load_source_8(src_ptr.add(col + 8));
                let e_lo = vsubq_s16(o_lo, s_lo);
                let e_hi = vsubq_s16(o_hi, s_hi);
                let bands = vshrq_n_u8::<3>(s_u8);
                let b0 = vgetq_lane_u8::<0>(bands);
                if vminvq_u8(vceqq_u8(bands, vdupq_n_u8(b0))) != 0 {
                    let b = usize::from(b0 & 31);
                    count0[b] += 16;
                    error0[b] += vaddlvq_s16(vaddq_s16(e_lo, e_hi));
                } else {
                    let mut b_arr = [0u8; 16];
                    let mut e_arr = [0i16; 16];
                    vst1q_u8(b_arr.as_mut_ptr(), bands);
                    vst1q_s16(e_arr.as_mut_ptr(), e_lo);
                    vst1q_s16(e_arr.as_mut_ptr().add(8), e_hi);
                    for k in (0..16).step_by(2) {
                        let i0 = usize::from(b_arr[k] & 31);
                        let i1 = usize::from(b_arr[k + 1] & 31);
                        count0[i0] += 1;
                        error0[i0] += i32::from(e_arr[k]);
                        count1[i1] += 1;
                        error1[i1] += i32::from(e_arr[k + 1]);
                    }
                }
                col += 16;
            }
            if col + 8 <= w {
                let s_lo = vld1q_s16(pix_ptr.add(col));
                let s_u8 = vmovn_u16(vreinterpretq_u16_s16(s_lo));
                let o_lo = load_source_8(src_ptr.add(col));
                let e_lo = vsubq_s16(o_lo, s_lo);
                let bands = vshr_n_u8::<3>(s_u8);
                let b0 = vget_lane_u8::<0>(bands);
                if vminv_u8(vceq_u8(bands, vdup_n_u8(b0))) != 0 {
                    let b = usize::from(b0 & 31);
                    count0[b] += 8;
                    error0[b] += vaddlvq_s16(e_lo);
                } else {
                    let mut b_arr = [0u8; 8];
                    let mut e_arr = [0i16; 8];
                    vst1_u8(b_arr.as_mut_ptr(), bands);
                    vst1q_s16(e_arr.as_mut_ptr(), e_lo);
                    for k in (0..8).step_by(2) {
                        let i0 = usize::from(b_arr[k] & 31);
                        let i1 = usize::from(b_arr[k + 1] & 31);
                        count0[i0] += 1;
                        error0[i0] += i32::from(e_arr[k]);
                        count1[i1] += 1;
                        error1[i1] += i32::from(e_arr[k + 1]);
                    }
                }
                col += 8;
            }
        }
        while col < w {
            let sample = pix_row[col];
            if (8..248).contains(&sample) {
                let b = usize::from(sample as u8 >> 3);
                count0[b] += 1;
                error0[b] += src_row[col].into() - i32::from(sample);
            }
            col += 1;
        }
    }
    for b in 1..31 {
        let count = count0[b] + count1[b];
        if count != 0 {
            stats.bands[b].add(i64::from(error0[b] + error1[b]), i64::from(count));
        }
    }
}

/// Fused NEON band + 4-direction edge statistics for an 8-bit CTU region (`w <= 64`, `h <= 64`).
///
/// Packs `reconstructed` (`0..=255`) and `error = source - reconstructed` once per strip into
/// L1-resident buffers so `source` and `reconstructed` are read once instead of up to five times,
/// and evaluates all four EO directions at 16 pixels per iteration.
pub(super) fn accumulate_region<T: Copy + Into<i32>>(
    source: &[T],
    src_width: usize,
    reconstructed: &[i16],
    stride: usize,
    rows: usize,
    xy: [usize; 2],
    width: usize,
    height: usize,
    modes: u8,
    stats: &mut SaoStatistics,
) {
    let [x, y] = xy;
    let w = width - x;
    let h = height - y;
    debug_assert!(w > 0 && h > 0 && w <= 64 && h <= 64);

    if modes & 2 == 0 {
        if modes & 1 != 0 {
            accumulate_bands_only(source, src_width, reconstructed, stride, xy, width, height, stats);
        }
        return;
    }

    const BUF_STRIDE: usize = 68;
    const MAX_STRIP: usize = 16;
    // Per row, each i16 error lane accumulates at most 8 additions (64 / 8).
    // For 8-bit inputs (|err| <= 255), 16 * 8 * 255 = 32,640 <= i16::MAX.
    // For wider inputs (e.g. 10-bit |err| <= 1023), 4 * 8 * 1023 = 32,736 <= i16::MAX.
    let strip_rows = if std::mem::size_of::<T>() == 1 { MAX_STRIP } else { 4 };
    let do_band = modes & 1 != 0;

    let mut recon_u8 = [0u8; (MAX_STRIP + 2) * BUF_STRIDE];
    let mut err_buf = [0i16; MAX_STRIP * 64];
    let mut band_count0 = [0u32; 32];
    let mut band_error0 = [0i32; 32];
    let mut band_count1 = [0u32; 32];
    let mut band_error1 = [0i32; 32];

    let left_pad = usize::from(x > 0);
    let right_pad = usize::from(width < stride);
    let copy_x = x - left_pad;
    let copy_len = w + left_pad + right_pad;
    let dst_col = 1 - left_pad;

    let mut sy = 0;
    while sy < h {
        let sh = (h - sy).min(strip_rows);
        let y0 = y + sy;
        let y1 = y0 + sh;

        unsafe {
            if y0 > 0 {
                let src = &reconstructed[(y0 - 1) * stride + copy_x..];
                pack_recon_row(recon_u8.as_mut_ptr().add(dst_col), src.as_ptr(), copy_len);
            }
            if y1 < rows {
                let src = &reconstructed[y1 * stride + copy_x..];
                pack_recon_row(
                    recon_u8.as_mut_ptr().add((sh + 1) * BUF_STRIDE + dst_col),
                    src.as_ptr(),
                    copy_len,
                );
            }
        }

        for r in 0..sh {
            let row = y0 + r;
            let src_row = &source[row * src_width + x..row * src_width + width];
            let pix_row = &reconstructed[row * stride + x..row * stride + width];
            let recon_row_off = (r + 1) * BUF_STRIDE;
            if left_pad != 0 {
                recon_u8[recon_row_off] = reconstructed[row * stride + x - 1] as u8;
            }
            if right_pad != 0 {
                recon_u8[recon_row_off + 1 + w] = reconstructed[row * stride + width] as u8;
            }
            let recon_dst = &mut recon_u8[recon_row_off + 1..recon_row_off + 1 + w];
            let err_row = &mut err_buf[r * 64..r * 64 + w];
            let mut col = 0;
            unsafe {
                let src_ptr = src_row.as_ptr();
                let pix_ptr = pix_row.as_ptr();
                while col + 16 <= w {
                    let s_lo = vld1q_s16(pix_ptr.add(col));
                    let s_hi = vld1q_s16(pix_ptr.add(col + 8));
                    let s_u8 = pack_i16x16_to_u8(s_lo, s_hi);
                    vst1q_u8(recon_dst.as_mut_ptr().add(col), s_u8);
                    let o_lo = load_source_8(src_ptr.add(col));
                    let o_hi = load_source_8(src_ptr.add(col + 8));
                    let e_lo = vsubq_s16(o_lo, s_lo);
                    let e_hi = vsubq_s16(o_hi, s_hi);
                    vst1q_s16(err_row.as_mut_ptr().add(col), e_lo);
                    vst1q_s16(err_row.as_mut_ptr().add(col + 8), e_hi);
                    if do_band {
                        let bands = vshrq_n_u8::<3>(s_u8);
                        let b0 = vgetq_lane_u8::<0>(bands);
                        if vminvq_u8(vceqq_u8(bands, vdupq_n_u8(b0))) != 0 {
                            let b = usize::from(b0 & 31);
                            band_count0[b] += 16;
                            band_error0[b] += vaddlvq_s16(vaddq_s16(e_lo, e_hi));
                        } else {
                            let mut b_arr = [0u8; 16];
                            vst1q_u8(b_arr.as_mut_ptr(), bands);
                            let e_slice = &err_row[col..col + 16];
                            for k in (0..16).step_by(2) {
                                let i0 = usize::from(b_arr[k] & 31);
                                let i1 = usize::from(b_arr[k + 1] & 31);
                                band_count0[i0] += 1;
                                band_error0[i0] += i32::from(e_slice[k]);
                                band_count1[i1] += 1;
                                band_error1[i1] += i32::from(e_slice[k + 1]);
                            }
                        }
                    }
                    col += 16;
                }
                if col + 8 <= w {
                    let s_lo = vld1q_s16(pix_ptr.add(col));
                    let s_u8 = vmovn_u16(vreinterpretq_u16_s16(s_lo));
                    vst1_u8(recon_dst.as_mut_ptr().add(col), s_u8);
                    let o_lo = load_source_8(src_ptr.add(col));
                    let e_lo = vsubq_s16(o_lo, s_lo);
                    vst1q_s16(err_row.as_mut_ptr().add(col), e_lo);
                    if do_band {
                        let bands = vshr_n_u8::<3>(s_u8);
                        let b0 = vget_lane_u8::<0>(bands);
                        if vminv_u8(vceq_u8(bands, vdup_n_u8(b0))) != 0 {
                            let b = usize::from(b0 & 31);
                            band_count0[b] += 8;
                            band_error0[b] += vaddlvq_s16(e_lo);
                        } else {
                            let mut b_arr = [0u8; 8];
                            vst1_u8(b_arr.as_mut_ptr(), bands);
                            let e_slice = &err_row[col..col + 8];
                            for k in (0..8).step_by(2) {
                                let i0 = usize::from(b_arr[k] & 31);
                                let i1 = usize::from(b_arr[k + 1] & 31);
                                band_count0[i0] += 1;
                                band_error0[i0] += i32::from(e_slice[k]);
                                band_count1[i1] += 1;
                                band_error1[i1] += i32::from(e_slice[k + 1]);
                            }
                        }
                    }
                    col += 8;
                }
            }
            while col < w {
                let s = pix_row[col];
                recon_dst[col] = s as u8;
                let e = src_row[col].into() - i32::from(s);
                err_row[col] = e as i16;
                if do_band && (8..248).contains(&s) {
                    let b = usize::from(s as u8 >> 3);
                    band_count0[b] += 1;
                    band_error0[b] += e;
                }
                col += 1;
            }
        }

        for (dir, (dx, dy)) in super::SAO_DIRECTIONS.into_iter().enumerate() {
            let dx_abs = dx.unsigned_abs();
            let dy_abs = dy.unsigned_abs();
            let left = x.max(dx_abs);
            let right = width.min(stride.saturating_sub(dx_abs));
            let top = y0.max(dy_abs);
            let bottom = y1.min(rows.saturating_sub(dy_abs));
            if left >= right || top >= bottom {
                continue;
            }
            let c_start = left - x;
            let len = right - left;
            let r_start = top - y0;
            let r_end = bottom - y0;
            let shift = dx + dy * BUF_STRIDE as isize;
            unsafe {
                let mut count8 = [vdupq_n_u8(0); 4];
                let mut err16 = [vdupq_n_s16(0); 4];
                let mut scalar_count = [0i64; 4];
                let mut scalar_error = [0i64; 4];
                let k_m2 = vdupq_n_s8(-2);
                let k_m1 = vdupq_n_s8(-1);
                let k_p1 = vdupq_n_s8(1);
                let k_p2 = vdupq_n_s8(2);
                let k_d = [
                    vget_low_s8(k_m2),
                    vget_low_s8(k_m1),
                    vget_low_s8(k_p1),
                    vget_low_s8(k_p2),
                ];
                let zero8 = vdup_n_u8(0);
                let rbase = recon_u8.as_ptr();
                let ebase = err_buf.as_ptr();
                for r in r_start..r_end {
                    let mid = (r + 1) * BUF_STRIDE + c_start + 1;
                    let mut p_s = rbase.add(mid);
                    let mut p_a = rbase.add(mid.wrapping_add_signed(-shift));
                    let mut p_b = rbase.add(mid.wrapping_add_signed(shift));
                    let mut p_e = ebase.add(r * 64 + c_start);
                    let mut rem = len;
                    while rem >= 16 {
                        let s = vld1q_u8(p_s);
                        let a = vld1q_u8(p_a);
                        let b = vld1q_u8(p_b);
                        let e_lo = vld1q_s16(p_e);
                        let e_hi = vld1q_s16(p_e.add(8));
                        let sign_a = vsubq_u8(vcltq_u8(s, a), vcgtq_u8(s, a));
                        let sign_b = vsubq_u8(vcltq_u8(s, b), vcgtq_u8(s, b));
                        let class = vreinterpretq_s8_u8(vaddq_u8(sign_a, sign_b));
                        for (bin, code) in [k_m2, k_m1, k_p1, k_p2].into_iter().enumerate() {
                            let mask = vceqq_s8(class, code);
                            count8[bin] = vsubq_u8(count8[bin], mask);
                            let ms = vreinterpretq_s8_u8(mask);
                            let m_lo = vmovl_s8(vget_low_s8(ms));
                            let m_hi = vmovl_high_s8(ms);
                            let sel = vaddq_s16(vandq_s16(e_lo, m_lo), vandq_s16(e_hi, m_hi));
                            err16[bin] = vaddq_s16(err16[bin], sel);
                        }
                        p_s = p_s.add(16);
                        p_a = p_a.add(16);
                        p_b = p_b.add(16);
                        p_e = p_e.add(16);
                        rem -= 16;
                    }
                    if rem >= 8 {
                        let s = vld1_u8(p_s);
                        let a = vld1_u8(p_a);
                        let b = vld1_u8(p_b);
                        let e = vld1q_s16(p_e);
                        let sign_a = vsub_u8(vclt_u8(s, a), vcgt_u8(s, a));
                        let sign_b = vsub_u8(vclt_u8(s, b), vcgt_u8(s, b));
                        let class = vreinterpret_s8_u8(vadd_u8(sign_a, sign_b));
                        for (bin, code) in k_d.into_iter().enumerate() {
                            let mask = vceq_s8(class, code);
                            count8[bin] = vsubq_u8(count8[bin], vcombine_u8(mask, zero8));
                            let m = vmovl_s8(vreinterpret_s8_u8(mask));
                            err16[bin] = vaddq_s16(err16[bin], vandq_s16(e, m));
                        }
                        p_s = p_s.add(8);
                        p_a = p_a.add(8);
                        p_b = p_b.add(8);
                        p_e = p_e.add(8);
                        rem -= 8;
                    }
                    for k in 0..rem {
                        let s = i32::from(*p_s.add(k));
                        let a = i32::from(*p_a.add(k));
                        let b = i32::from(*p_b.add(k));
                        let c = (s - a).signum() + (s - b).signum();
                        let bin = match c {
                            -2 => 0,
                            -1 => 1,
                            1 => 2,
                            2 => 3,
                            _ => continue,
                        };
                        scalar_count[bin] += 1;
                        scalar_error[bin] += i64::from(*p_e.add(k));
                    }
                }
                for bin in 0..4 {
                    stats.edges[dir][bin].add(
                        i64::from(vaddlvq_s16(err16[bin])) + scalar_error[bin],
                        i64::from(vaddlvq_u8(count8[bin])) + scalar_count[bin],
                    );
                }
            }
        }

        sy += sh;
    }

    if do_band {
        for b in 1..31 {
            let count = band_count0[b] + band_count1[b];
            if count != 0 {
                stats.bands[b].add(i64::from(band_error0[b] + band_error1[b]), i64::from(count));
            }
        }
    }
}

pub(super) fn apply_band_region(
    output: &mut [u8],
    stride: usize,
    rows: usize,
    [x, y]: [usize; 2],
    side: usize,
    start: usize,
    offsets: [i8; 4],
) {
    if offsets == [0; 4] {
        return;
    }
    let bottom = (y + side).min(rows);
    let right = (x + side).min(stride);
    if x >= right || y >= bottom {
        return;
    }
    let len = right - x;
    let mut pos = [0u8; 16];
    let mut neg = [0u8; 16];
    for (i, &v) in offsets.iter().enumerate() {
        if v > 0 {
            pos[i] = v as u8;
        } else {
            neg[i] = v.unsigned_abs();
        }
    }
    let mut bands_scalar = [0i8; 32];
    for (i, value) in offsets.into_iter().enumerate() {
        bands_scalar[(start + i) & 31] = value;
    }
    unsafe {
        let pos_tbl = vld1q_u8(pos.as_ptr());
        let neg_tbl = vld1q_u8(neg.as_ptr());
        let start_q = vdupq_n_u8((start & 31) as u8);
        let mask31_q = vdupq_n_u8(31);
        let start_d = vdup_n_u8((start & 31) as u8);
        let mask31_d = vdup_n_u8(31);
        for row in y..bottom {
            let row_slice = &mut output[row * stride + x..row * stride + right];
            let ptr = row_slice.as_mut_ptr();
            let mut col = 0;
            while col + 16 <= len {
                let s = vld1q_u8(ptr.add(col));
                let band = vshrq_n_u8::<3>(s);
                let rel = vandq_u8(vsubq_u8(band, start_q), mask31_q);
                let add = vqtbl1q_u8(pos_tbl, rel);
                let sub = vqtbl1q_u8(neg_tbl, rel);
                vst1q_u8(ptr.add(col), vqsubq_u8(vqaddq_u8(s, add), sub));
                col += 16;
            }
            if col + 8 <= len {
                let s = vld1_u8(ptr.add(col));
                let band = vshr_n_u8::<3>(s);
                let rel = vand_u8(vsub_u8(band, start_d), mask31_d);
                let add = vqtbl1_u8(pos_tbl, rel);
                let sub = vqtbl1_u8(neg_tbl, rel);
                vst1_u8(ptr.add(col), vqsub_u8(vqadd_u8(s, add), sub));
                col += 8;
            }
            for sample in &mut row_slice[col..] {
                *sample = sample.saturating_add_signed(bands_scalar[usize::from(*sample >> 3)]);
            }
        }
    }
}

pub(super) fn apply_edge_region(
    output: &mut [u8],
    reconstructed: &[i16],
    stride: usize,
    rows: usize,
    [x, y]: [usize; 2],
    side: usize,
    direction: usize,
    offsets: [i8; 4],
) {
    if offsets == [0; 4] {
        return;
    }
    let (dx, dy) = super::SAO_DIRECTIONS[direction];
    let dx_abs = dx.unsigned_abs();
    let dy_abs = dy.unsigned_abs();
    let left = x.max(dx_abs);
    let right = (x + side).min(stride).min(stride.saturating_sub(dx_abs));
    let top = y.max(dy_abs);
    let bottom = (y + side).min(rows).min(rows.saturating_sub(dy_abs));
    if left >= right || top >= bottom {
        return;
    }
    let len = right - left;
    let shift = dx + dy * stride as isize;
    let raw = [offsets[0], offsets[1], 0, offsets[2], offsets[3]];
    let mut pos = [0u8; 16];
    let mut neg = [0u8; 16];
    for (i, &v) in raw.iter().enumerate() {
        if v > 0 {
            pos[i] = v as u8;
        } else {
            neg[i] = v.unsigned_abs();
        }
    }
    unsafe {
        let pos_tbl = vld1q_u8(pos.as_ptr());
        let neg_tbl = vld1q_u8(neg.as_ptr());
        let two_q = vdupq_n_u8(2);
        let two_d = vdup_n_u8(2);
        for row in top..bottom {
            let middle = row * stride + left;
            let first = middle.wrapping_add_signed(-shift);
            let last = middle.wrapping_add_signed(shift);
            let out_row = &mut output[middle..middle + len];
            let pix_row = &reconstructed[middle..middle + len];
            let a_row = &reconstructed[first..first + len];
            let b_row = &reconstructed[last..last + len];
            let p_s = pix_row.as_ptr();
            let p_a = a_row.as_ptr();
            let p_b = b_row.as_ptr();
            let p_out = out_row.as_mut_ptr();
            let mut col = 0;
            while col + 16 <= len {
                let s = pack_i16x16_to_u8(vld1q_s16(p_s.add(col)), vld1q_s16(p_s.add(col + 8)));
                let na = pack_i16x16_to_u8(vld1q_s16(p_a.add(col)), vld1q_s16(p_a.add(col + 8)));
                let nb = pack_i16x16_to_u8(vld1q_s16(p_b.add(col)), vld1q_s16(p_b.add(col + 8)));
                let sign_a = vsubq_u8(vcltq_u8(s, na), vcgtq_u8(s, na));
                let sign_b = vsubq_u8(vcltq_u8(s, nb), vcgtq_u8(s, nb));
                let idx = vaddq_u8(vaddq_u8(two_q, sign_a), sign_b);
                let add = vqtbl1q_u8(pos_tbl, idx);
                let sub = vqtbl1q_u8(neg_tbl, idx);
                vst1q_u8(p_out.add(col), vqsubq_u8(vqaddq_u8(s, add), sub));
                col += 16;
            }
            if col + 8 <= len {
                let s = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(p_s.add(col))));
                let na = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(p_a.add(col))));
                let nb = vmovn_u16(vreinterpretq_u16_s16(vld1q_s16(p_b.add(col))));
                let sign_a = vsub_u8(vclt_u8(s, na), vcgt_u8(s, na));
                let sign_b = vsub_u8(vclt_u8(s, nb), vcgt_u8(s, nb));
                let idx = vadd_u8(vadd_u8(two_d, sign_a), sign_b);
                let add = vqtbl1_u8(pos_tbl, idx);
                let sub = vqtbl1_u8(neg_tbl, idx);
                vst1_u8(p_out.add(col), vqsub_u8(vqadd_u8(s, add), sub));
                col += 8;
            }
            for i in col..len {
                let before = pix_row[i];
                let class = super::edge_column(before, a_row[i], b_row[i]);
                if class != 2 {
                    out_row[i] = (before as u8).saturating_add_signed(raw[class]);
                }
            }
        }
    }
}
