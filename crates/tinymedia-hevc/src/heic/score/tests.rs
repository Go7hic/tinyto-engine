use super::*;

#[test]
fn fast_kernels_match_upstream_bits() {
    assert!(srgb_eotf_matches_upstream());
    assert!(xyb_matches_upstream());
    let consts = fast_gaussian_consts().expect("fast Gaussian constants should match upstream");

    // Vectorized NEON cbrtf initial approximation bit-exactness across edge bit patterns.
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let samples: [f32; 12] = [
            0.0,
            -0.0,
            f32::from_bits(1),
            f32::from_bits(2),
            f32::from_bits(3),
            K_B0,
            0.5,
            1.0,
            -1.25,
            f32::from_bits(0x7FFF_FFFD),
            f32::from_bits(0x7FFF_FFFE),
            f32::from_bits(0x7FFF_FFFF),
        ];
        for chunk in samples.chunks_exact(4) {
            let mut got = [0.0f32; 4];
            unsafe {
                let v = vld1q_f32(chunk.as_ptr());
                vst1q_f32(got.as_mut_ptr(), cbrtf_init_approx_x4_neon(v));
            }
            for k in 0..4 {
                assert_eq!(
                    got[k].to_bits(),
                    cbrtf_init_approx(chunk[k]).to_bits(),
                    "cbrtf_init_approx_x4_neon bits mismatch for 0x{:08x}",
                    chunk[k].to_bits()
                );
            }
        }
    }

    // Dense sRGB EOTF sweep including the linear/power boundary.
    let mut srgb_pixels = Vec::with_capacity(515);
    for i in 0..515usize {
        let v = i as f32 / 514.0;
        srgb_pixels.push([v, (v * 0.1).min(1.0), (1.0 - v).max(0.0)]);
    }
    let upstream_lin = LinearRgb::try_from(
        Rgb::new(
            srgb_pixels.clone(),
            srgb_pixels.len(),
            1,
            TransferCharacteristic::SRGB,
            ColorPrimaries::BT709,
        )
        .unwrap(),
    )
    .unwrap();
    let fast_lin = rgb_to_linear(
        Rgb::new(
            srgb_pixels,
            515,
            1,
            TransferCharacteristic::SRGB,
            ColorPrimaries::BT709,
        )
        .unwrap(),
    )
    .unwrap();
    for (i, (e, a)) in upstream_lin
        .data()
        .iter()
        .zip(fast_lin.data().iter())
        .enumerate()
    {
        for c in 0..3 {
            assert_eq!(e[c].to_bits(), a[c].to_bits(), "srgb_eotf pixel {i} ch {c}");
        }
    }

    // Fused LinearRgb -> positive planar XYB bit-exactness check.
    let mut upstream_xyb = Xyb::from(upstream_lin.clone());
    make_positive_xyb(&mut upstream_xyb);
    let expected_planes = xyb_to_planar(&upstream_xyb);
    let mut actual_planes: Planes = std::array::from_fn(|_| vec![0.0f32; 515]);
    linear_to_positive_planar_xyb_fast(upstream_lin.data(), &mut actual_planes);
    for c in 0..3 {
        for i in 0..515 {
            assert_eq!(
                expected_planes[c][i].to_bits(),
                actual_planes[c][i].to_bits(),
                "xyb pixel {i} ch {c}"
            );
        }
    }

    // Fast RecursiveGaussian blur bit-exactness across edge, small, and multi-strip sizes.
    for (w, h) in [(4, 4), (8, 8), (9, 10), (10, 9), (17, 13), (39, 21), (132, 98)] {
        let len = w * h;
        let plane: Vec<f32> = (0..len)
            .map(|i| ((i * 29 + 7) % 1021) as f32 / 1020.0)
            .collect();
        let mut upstream = Blur::new(w, h);
        let expected = upstream.blur(&[plane.clone(), plane.clone(), plane.clone()]);
        let mut temp = vec![0.0f32; len];
        let mut actual = vec![0.0f32; len];
        horizontal_pass(&plane, &mut temp, w, h, consts);
        vertical_pass(&temp, &mut actual, w, h, consts);
        for i in 0..len {
            assert_eq!(
                expected[0][i].to_bits(),
                actual[i].to_bits(),
                "blur {w}x{h} idx {i}"
            );
        }
    }
}

#[test]
fn cached_scores_match_upstream_bits_for_each_reconstruction() {
    for (w, h) in [
        (8, 8),
        (17, 13),
        (18, 30),
        (64, 36),
        (112, 112),
        (113, 113),
        (132, 98),
        (320, 192),
    ] {
        let cache = ScoreCache::default();
        let make = |seed: usize| {
            let pixels = (0..w * h)
                .map(|i| {
                    std::array::from_fn(|c| {
                        ((i * 13 + c * 71 + seed * 31) % 1021) as f32 / 1020.0
                    })
                })
                .collect();
            Rgb::new(
                pixels,
                w,
                h,
                TransferCharacteristic::SRGB,
                ColorPrimaries::BT709,
            )
            .unwrap()
        };
        for seed in 0..10 {
            let chroma = vec![seed as u8; w * h / 4];
            let luma = vec![0; w * h];
            for delta in 0..2 {
                let expected =
                    ssimulacra2::compute_frame_ssimulacra2(make(seed), make(seed + delta))
                        .unwrap();
                let pair = score_pair(make(seed), make(seed + delta)).unwrap();
                assert_eq!(
                    pair.to_bits(),
                    expected.to_bits(),
                    "pair {w}x{h} {seed} + {delta}"
                );
                let actual = cache
                    .score(
                        [&luma, &chroma, &chroma],
                        || Some(make(seed)),
                        make(seed + delta),
                    )
                    .unwrap();
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{w}x{h} {seed} + {delta}"
                );
            }
        }
    }
}

#[test]
fn fused_yuv420_matches_reference_rgb_bits() {
    assert!(yuv420_fused_matches_reference());
    for &(w, h, pad_rec) in &[
        (8usize, 8usize, false),
        (16, 16, false),
        (16, 16, true),
        (19, 17, false),
        (17, 19, true),
        (18, 30, true),
        (64, 36, true),
        (128, 128, true),
        (132, 98, true),
        (196, 20, true),
    ] {
        let cw = w >> 1;
        let ch = h >> 1;
        let rec_stride = if pad_rec {
            w.next_multiple_of(16) + 16
        } else {
            w
        };
        let rec_c_stride = rec_stride >> 1;
        let cache = ScoreCache::default();

        let make_plane = |width: usize, height: usize, stride: usize, seed: usize, salt: usize| {
            let mut buf = vec![0xCCu8; height * stride];
            for y in 0..height {
                for x in 0..width {
                    buf[y * stride + x] =
                        ((y * 37 + x * 19 + seed * 53 + salt * 97) % 256) as u8;
                }
            }
            buf
        };

        for seed in 0..3usize {
            let src_y = make_plane(w, h, w, seed, 1);
            let src_cb = make_plane(cw, ch, cw, seed, 2);
            let src_cr = make_plane(cw, ch, cw, seed, 3);
            let src_frame = Yuv420Frame {
                planes: [&src_y, &src_cb, &src_cr],
                width: w,
                height: h,
                y_stride: w,
                c_stride: cw,
            };
            for delta in 0..3usize {
                let rec_y = make_plane(w, h, rec_stride, seed + delta, 1 + delta);
                let rec_cb = make_plane(cw, ch, rec_c_stride, seed + delta, 2 + delta);
                let rec_cr = make_plane(cw, ch, rec_c_stride, seed + delta, 3 + delta);
                let rec_frame = Yuv420Frame {
                    planes: [&rec_y, &rec_cb, &rec_cr],
                    width: w,
                    height: h,
                    y_stride: rec_stride,
                    c_stride: rec_c_stride,
                };

                let ref_src = yuv420_to_rgb_reference(src_frame).unwrap();
                let ref_rec = yuv420_to_rgb_reference(rec_frame).unwrap();
                let expected_upstream =
                    ssimulacra2::compute_frame_ssimulacra2(ref_src.clone(), ref_rec.clone())
                        .unwrap();
                let expected_pair = score_pair(ref_src, ref_rec).unwrap();
                let fused_pair = score_yuv420_pair(src_frame, rec_frame).unwrap();
                let fused_cached = cache.score_yuv420(src_frame, rec_frame).unwrap();

                assert_eq!(
                    expected_pair.to_bits(),
                    expected_upstream.to_bits(),
                    "ref pair {w}x{h} pad={pad_rec} seed={seed} delta={delta}"
                );
                assert_eq!(
                    fused_pair.to_bits(),
                    expected_upstream.to_bits(),
                    "fused pair {w}x{h} pad={pad_rec} seed={seed} delta={delta}"
                );
                assert_eq!(
                    fused_cached.to_bits(),
                    expected_upstream.to_bits(),
                    "fused cached {w}x{h} pad={pad_rec} seed={seed} delta={delta}"
                );
            }
        }
    }
}

#[test]
fn metal_ssimulacra2_matches_cpu_when_available() {
    if !super::super::metal::is_available() {
        return;
    }
    for &(w, h, pad_rec) in &[(128usize, 96usize, false), (1280, 720, true), (720, 1280, true), (1920, 1080, true)] {
        let cw = w >> 1;
        let ch = h >> 1;
        let rec_stride = if pad_rec { w.next_multiple_of(16) + 16 } else { w };
        let rec_c_stride = rec_stride >> 1;
        let mut src_y = vec![0u8; w * h];
        let mut src_cb = vec![0u8; cw * ch];
        let mut src_cr = vec![0u8; cw * ch];
        let mut rec_y = vec![0u8; rec_stride * h];
        let mut rec_cb = vec![0u8; rec_c_stride * ch];
        let mut rec_cr = vec![0u8; rec_c_stride * ch];
        for y in 0..h {
            for x in 0..w {
                let v = (((x * 3 + y * 5) ^ ((x >> 2) * (y >> 2))) & 0xFF) as u8;
                let clamped = v.clamp(16, 235);
                src_y[y * w + x] = clamped;
                let noise = (((x * 11 + y * 7) % 13) as i32) - 6;
                rec_y[y * rec_stride + x] = (i32::from(clamped) + noise).clamp(16, 235) as u8;
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                let cb = (80 + ((x * 7 + y * 3) % 96)) as u8;
                let cr = (84 + ((x * 5 + y * 9) % 88)) as u8;
                src_cb[y * cw + x] = cb;
                src_cr[y * cw + x] = cr;
                rec_cb[y * rec_c_stride + x] = cb.saturating_add(((x + y) % 5) as u8).saturating_sub(2);
                rec_cr[y * rec_c_stride + x] = cr.saturating_add(((x * 3 + y) % 5) as u8).saturating_sub(2);
            }
        }
        let src_frame = Yuv420Frame {
            planes: [&src_y, &src_cb, &src_cr],
            width: w,
            height: h,
            y_stride: w,
            c_stride: cw,
        };
        let rec_frame = Yuv420Frame {
            planes: [&rec_y, &rec_cb, &rec_cr],
            width: w,
            height: h,
            y_stride: rec_stride,
            c_stride: rec_c_stride,
        };
        let t0 = std::time::Instant::now();
        let cpu = score_yuv420_pair(src_frame, rec_frame).unwrap();
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Warmup + measure GPU
        let _ = score_yuv420_pair_metal(src_frame, rec_frame).unwrap();
        let t1 = std::time::Instant::now();
        let gpu = score_yuv420_pair_metal(src_frame, rec_frame).unwrap();
        let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let diff = (cpu - gpu).abs();
        eprintln!("SSIM2 {w}x{h}: cpu={cpu:.6} ({cpu_ms:.2}ms) gpu={gpu:.6} ({gpu_ms:.2}ms) diff={diff:.6}");
        assert!(
            diff < 0.05,
            "Metal SSIMULACRA2 diverged on {w}x{h}: cpu={cpu:.6} gpu={gpu:.6} diff={diff:.6}"
        );
    }
}
