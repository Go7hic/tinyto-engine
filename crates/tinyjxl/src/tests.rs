use super::{
    DecodeError, EncodeError, Pixels, decode, encode_indexed, encode_lossless, encode_quantized,
    VarDctOptions, encode_squeezed, encode_squeezed_xyb, encode_subsampled, encode_vardct,
};

#[test]
fn rejects_invalid_rasters() {
    assert_eq!(
        encode_lossless(Pixels::Rgb(&[]), 0, 1),
        Err(EncodeError::Dimensions)
    );
    assert_eq!(
        encode_lossless(Pixels::Rgba(&[]), 16_384, 16_384),
        Err(EncodeError::Dimensions)
    );
    assert_eq!(
        encode_lossless(Pixels::Rgba(&[0; 3]), 1, 1),
        Err(EncodeError::RasterLength)
    );
}

#[test]
fn readback_checks_the_stream_boundary() {
    let expected = [12, 33, 190, 0].repeat(651);
    let encoded = encode_lossless(Pixels::Rgba(&expected), 31, 21).unwrap();
    let decoded = decode(&encoded).unwrap();
    assert_eq!(
        (decoded.width, decoded.height, decoded.channels),
        (31, 21, 4)
    );
    assert_eq!(decoded.samples, expected);
    assert!(decode(&encoded[..encoded.len() - 1]).is_err());
    let mut trailing = encoded;
    trailing.push(0);
    assert_eq!(decode(&trailing), Err(DecodeError::TrailingData));
}

fn vardct_fixtures() -> impl Iterator<Item = (u32, u32, u8, Vec<u8>, Vec<u8>)> {
    [
        (1, 1, 8, 0, 3),
        (63, 49, 16, 1, 4),
        (265, 269, 32, 3, 4),
        (2057, 29, 16, 1, 4),
        (37, 2061, 32, 2, 3),
    ]
    .into_iter()
    .map(|(width, height, max_transform, epf, channels)| {
        let pixels: Vec<_> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                let fine = if x < 32 { 0 } else { ((x ^ (y * 3)) & 7) as u8 };
                [
                    70 + (x % 64) as u8 + fine,
                    100 + (y % 80) as u8,
                    150 + ((x + y) % 40) as u8 - fine,
                    ((x * 11 + y * 17) & 255) as u8,
                ]
                .into_iter()
                .take(usize::from(channels))
            })
            .collect();
        let settings = VarDctOptions {
            precision: 16,
            prefilter: if epf == 0 { 0 } else { 65 },
            max_transform,
            merge_tolerance: 190,
            epf,
            spectral_bias: if epf == 0 { 0 } else { -65 },
            dc_chroma_percent: [92, 80],
            scale_percent: 91,
            local_chroma: true,
            ..Default::default()
        };
        let input = if channels == 4 {
            Pixels::Rgba(&pixels)
        } else {
            Pixels::Rgb(&pixels)
        };
        let encoded = encode_vardct(input, width, height, settings).unwrap();
        (width, height, channels, pixels, encoded)
    })
}

#[test]
fn vardct_reads_single_and_multiple_groups() {
    for (width, height, channels, pixels, encoded) in vardct_fixtures() {
        let raster = decode(&encoded).unwrap();
        assert_eq!(
            (raster.width, raster.height, raster.channels),
            (width, height, channels)
        );
        if channels == 4 {
            assert!(
                pixels[3..]
                    .iter()
                    .step_by(4)
                    .eq(raster.samples[3..].iter().step_by(4))
            );
        }
        let error: u64 = pixels
            .iter()
            .zip(&raster.samples)
            .map(|(a, b)| u64::from(a.abs_diff(*b)))
            .sum();
        assert!(error < 6 * pixels.len() as u64, "{width} × {height}");
        assert_eq!(
            decode(&encoded[..encoded.len() - 1]),
            Err(DecodeError::Truncated)
        );
    }
}

#[test]
#[ignore = "requires TINYIMG_DJXL pointing to an independent JPEG XL decoder"]
fn vardct_samples_match_an_independent_decoder() {
    let djxl = std::env::var_os("TINYIMG_DJXL").expect("set TINYIMG_DJXL");
    let scratch = std::env::temp_dir().join(format!("tinyimg-vardct-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    for (width, height, _, _, encoded) in vardct_fixtures() {
        let input = scratch.join(format!("{width}-{height}.jxl"));
        let output = input.with_extension("pam");
        std::fs::write(&input, &encoded).unwrap();
        let status = std::process::Command::new(&djxl)
            .args([&input, &output])
            .args(["--quiet", "--num_threads=2"])
            .status()
            .unwrap();
        assert!(status.success(), "{width} × {height}");
        let reference = std::fs::read(&output).unwrap();
        let marker = b"ENDHDR\n";
        let at = reference
            .windows(marker.len())
            .position(|part| part == marker)
            .unwrap();
        let reference = &reference[at + marker.len()..];
        let native = decode(&encoded).unwrap();
        assert_eq!(native.samples.len(), reference.len());
        let delta = native
            .samples
            .iter()
            .zip(reference)
            .map(|(a, b)| a.abs_diff(*b))
            .max();
        assert!(delta <= Some(1), "{width} × {height}: {delta:?}");
    }
    std::fs::remove_dir_all(scratch).unwrap();
}

#[test]
fn container_readback_reassembles_ordered_stream_fragments() {
    let pixels = [99, 40, 17, 2].repeat(54);
    let stream = encode_lossless(Pixels::Rgba(&pixels), 6, 9).unwrap();
    let signature = b"\0\0\0\x0cJXL \x0d\x0a\x87\x0a";
    let append_box = |target: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]| {
        target.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        target.extend_from_slice(kind);
        target.extend_from_slice(payload);
    };
    let mut whole = signature.to_vec();
    append_box(&mut whole, b"jxlc", &stream);
    assert_eq!(decode(&whole).unwrap().samples, pixels);
    let mut parts = signature.to_vec();
    let mut first = vec![0; 4];
    first.extend_from_slice(&stream[..9]);
    append_box(&mut parts, b"jxlp", &first);
    assert_eq!(decode(&parts), Err(DecodeError::Truncated));
    let mut last = 0x8000_0001u32.to_be_bytes().to_vec();
    last.extend_from_slice(&stream[9..]);
    append_box(&mut parts, b"jxlp", &last);
    assert_eq!(decode(&parts).unwrap().samples, pixels);
    append_box(&mut parts, b"jxlp", &last);
    assert_eq!(decode(&parts), Err(DecodeError::Invalid));
}

#[test]
fn quantized_long_runs_preserve_alpha() {
    let (width, height) = (512, 512);
    let samples = [83, 83, 83, 113].repeat((width * height) as usize);
    let encoded = encode_quantized(Pixels::Rgba(&samples), width, height, 12, 24).unwrap();
    let decoded = decode(&encoded).unwrap();
    assert_eq!(
        (decoded.width, decoded.height, decoded.channels),
        (width, height, 4)
    );
    assert!(
        decoded
            .samples
            .chunks_exact(4)
            .all(|p| p == [84, 84, 84, 113])
    );
}

#[test]
fn squeeze_round_trips_odd_dimensions_and_keeps_alpha_when_quantized() {
    for (width, height) in [(33, 17), (1, 19), (21, 1)] {
        let samples: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                [
                    (i * 19) as u8,
                    (i * 71) as u8,
                    (i * 101) as u8,
                    (i * 13) as u8,
                ]
            })
            .collect();
        let pixels = Pixels::Rgba(&samples);
        for (luma, chroma) in [(1, 1), (12, 160)] {
            let encoded = encode_squeezed(pixels, width, height, 5, luma, chroma).unwrap();
            let decoded = decode(&encoded).unwrap();
            assert_eq!(
                (decoded.width, decoded.height, decoded.channels),
                (width, height, 4)
            );
            if luma == 1 {
                assert_eq!(decoded.samples, samples);
            }
            assert!(
                decoded
                    .samples
                    .iter()
                    .skip(3)
                    .step_by(4)
                    .eq(samples.iter().skip(3).step_by(4))
            );
        }
        let encoded = encode_squeezed_xyb(pixels, width, height, 3, [12, 48, 64]).unwrap();
        let decoded = decode(&encoded).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.channels),
            (width, height, 4)
        );
        assert!(
            decoded
                .samples
                .iter()
                .skip(3)
                .step_by(4)
                .eq(samples.iter().skip(3).step_by(4))
        );
    }
}

#[test]
fn indexed_and_subsampled_export_same_canvas_and_alpha() {
    let samples: Vec<u8> = (0..153)
        .flat_map(|i| [(i * 9) as u8, (i * 4) as u8, (i * 7) as u8, 255])
        .collect();
    let pixels = Pixels::Rgba(&samples);
    for encoded in [
        encode_indexed(pixels, 17, 9, 8).unwrap(),
        encode_subsampled(pixels, 17, 9, 2, 0).unwrap(),
        encode_subsampled(pixels, 17, 9, 4, 1).unwrap(),
    ] {
        let decoded = decode(&encoded).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.channels),
            (17, 9, 4)
        );
        assert_ne!(decoded.samples, samples);
        assert!(
            decoded
                .samples
                .iter()
                .skip(3)
                .step_by(4)
                .all(|&alpha| alpha == 255)
        );
    }
    let mut transparent = samples;
    transparent[3] = 0;
    assert_eq!(
        encode_subsampled(Pixels::Rgba(&transparent), 17, 9, 2, 0),
        Err(EncodeError::Unsupported)
    );
    let encoded = encode_indexed(Pixels::Rgba(&transparent), 17, 9, 8).unwrap();
    assert_eq!(decode(&encoded).unwrap().samples[3], 0);
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_prefix_counts_preserve_the_serial_bitstream() {
    let (width, height) = (2049, 1953);
    let samples: Vec<_> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                [
                    (x / 8 + y) as u8,
                    (x / 3 + y / 9) as u8,
                    (x ^ y) as u8,
                    (x / 16) as u8,
                ]
            })
        })
        .collect();
    let image = super::Image {
        width,
        height,
        samples: &samples,
        channels: 4,
    };
    let encode = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            image
                .encode_below(None, false, false, usize::MAX - 1)
                .unwrap()
        })
    };
    assert_eq!(encode(1), encode(2));
}

#[test]
#[ignore = "requires TINYIMG_DJXL pointing to an independent JPEG XL decoder"]
fn exact_pixels_with_djxl() {
    let djxl = std::env::var_os("TINYIMG_DJXL").expect("set TINYIMG_DJXL");
    let scratch = std::env::temp_dir().join(format!("tinyimg-jxl-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let jxl = scratch.join("test.jxl");
    let pam = scratch.join("test.pam");
    for (width, height, alpha) in [
        (1, 1, false),
        (1, 47, true),
        (47, 1, false),
        (1024, 1, true),
        (7, 1024, true),
        (128, 64, false),
        (173, 199, true),
        (17, 257, true),
        (257, 265, false),
        (257, 265, true),
        (512, 256, false),
        (529, 513, true),
        (33, 2049, true),
        (2064, 384, false),
    ] {
        let patterns = if width > 2048 {
            3..4
        } else if alpha || width >= 128 {
            0..9
        } else {
            0..3
        };
        for pattern in patterns {
            let mut expected = Vec::new();
            let mut random = 31337u32;
            for y in 0..height {
                for x in 0..width {
                    let pixel = match pattern {
                        0 => [32, 128, 97, 0],
                        1 => [x as u8, (x * 3 + y / 5) as u8, y as u8, 0],
                        4 => [(x % 8) as u8 * 32, ((x + y) % 4) as u8 * 64, 96, y as u8],
                        5 => {
                            let k = ((x / 3 + y / 5) % 32) as u8;
                            [k * 7, k * 3, 255 - k * 5, ((x / 7 + y / 11) % 4) as u8 * 85]
                        }
                        6 => {
                            let k = ((x + 17 * y) % 512) as u16;
                            [k as u8, (k >> 8) as u8, 73, k.wrapping_mul(37) as u8]
                        }
                        8 => [
                            (255 * x / width) as u8,
                            (255 * y / height) as u8,
                            0,
                            y as u8,
                        ],
                        _ => std::array::from_fn(|_| {
                            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            let value = (random >> 24) as u8;
                            if pattern == 3 && y < 256 {
                                96 + (value & 7)
                            } else if pattern == 7 {
                                value & 252
                            } else {
                                value
                            }
                        }),
                    };
                    expected.extend_from_slice(&pixel[..3 + usize::from(alpha)]);
                }
            }
            let pixels = if alpha {
                Pixels::Rgba(&expected)
            } else {
                Pixels::Rgb(&expected)
            };
            let image = super::Image {
                width: width as usize,
                height: height as usize,
                samples: &expected,
                channels: 3 + usize::from(alpha),
            };
            let mut candidates = vec![
                encode_lossless(pixels, width, height).unwrap(),
                // Check the long parser even when the entry point picks the short parse.
                image.encode(None, true, true),
                super::photo::encode(&image),
            ];
            if (width, height, pattern) == (257, 265, 6) {
                candidates.push(super::photo::encode_rgb(&image));
            }
            if pattern == 8 && width.min(height) > 1 && width.max(height) <= 1024 {
                candidates.push(super::photo::encode_separable(&image).unwrap());
            }
            if let Some(palette) = super::Palette::from_image(&image, image.channels) {
                if width <= super::PALETTE_GROUP as u32 && height <= super::PALETTE_GROUP as u32 {
                    candidates.extend(super::photo::palette_candidates(&image, &palette));
                }
                // Exercise the candidate even when the public entry point keeps another parse.
                candidates.push(
                    image
                        .encode_with_parser(Some(&palette), true, false, usize::MAX, true)
                        .unwrap(),
                );
            }
            if (4..=6).contains(&pattern) {
                let rgb_palette = super::Palette::from_image(&image, 3).unwrap();
                candidates.push(image.encode(Some(&rgb_palette), false, false));
                candidates.push(image.encode(Some(&rgb_palette), true, false));
                if width <= super::PALETTE_GROUP as u32 && height <= super::PALETTE_GROUP as u32 {
                    candidates.extend(super::photo::palette_candidates(&image, &rgb_palette));
                }
                candidates.push(
                    image
                        .encode_with_parser(Some(&rgb_palette), true, false, usize::MAX, true)
                        .unwrap(),
                );
            }
            for (candidate, encoded) in candidates.into_iter().enumerate() {
                let native = decode(&encoded).unwrap_or_else(|error| {
                    panic!("{width} × {height}, pattern {pattern}, candidate {candidate}: {error}")
                });
                assert_eq!(
                    (native.width, native.height, native.channels as usize),
                    (width, height, 3 + usize::from(alpha))
                );
                assert!(
                    native.samples == expected,
                    "{width} × {height}, pattern {pattern}, candidate {candidate}: native readback differs"
                );
                std::fs::write(&jxl, encoded).unwrap();
                let output = std::process::Command::new(&djxl)
                    .arg(&jxl)
                    .arg(&pam)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{width} × {height}, pattern {pattern}: {}",
                    String::from_utf8_lossy(&output.stderr),
                );
                let decoded = std::fs::read(&pam).unwrap();
                let marker = b"ENDHDR\n";
                let header_end = decoded
                    .windows(marker.len())
                    .position(|w| w == marker)
                    .unwrap();
                let header = std::str::from_utf8(&decoded[..header_end]).unwrap();
                for field in [format!("WIDTH {width}"), format!("HEIGHT {height}")] {
                    assert!(header.lines().any(|line| line == field), "{header}");
                }
                assert!(
                    decoded[header_end + marker.len()..] == expected,
                    "{width} × {height}, pattern {pattern}: decoded pixels differ"
                );
            }
        }
    }
    std::fs::remove_dir_all(scratch).unwrap();
}
#[test]
fn copy_probe_does_not_bypass_the_context_model() {
    let (width, height) = (256, 256);
    let mut random = 7u32;
    let mut noise = |modulus: u32| {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((random >> 24) % modulus) as u8
    };
    // Repeated tiles sit exactly in the rows the copy probe samples; varied noise fills the rest.
    let tile: Vec<[u8; 3]> = (0..128)
        .map(|_| std::array::from_fn(|_| noise(32)))
        .collect();
    let span = height - 8;
    let strips = [span / 4, span / 2, span * 3 / 4];
    let mut samples = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            if strips.iter().any(|&s| (s..s + 8).contains(&y)) && (32..224).contains(&x) {
                let [r, g, b] = tile[y % 8 * 16 + x % 16];
                samples.extend_from_slice(&[60 + r, 90 + g, 120 + b]);
            } else {
                let modulus = if (x / 32) % 2 == 1 { 64 } else { 2 };
                for base in [x / 4 + 20, y / 2 + 40, (x / 4 + y) / 4 + 10] {
                    samples.push((base as u8).wrapping_add(noise(modulus)));
                }
            }
        }
    }
    let image = super::Image {
        width,
        height,
        samples: &samples,
        channels: 3,
    };
    assert!(super::Palette::from_image(&image, 3).is_none());
    let identity = image.match_candidate().expect("tiles pass the copy probe");
    let photo = super::photo::encode(&image).len();
    let long = image.encode(None, true, identity).len();
    assert!(photo < long, "fixture should favor the context model");
    let output = encode_lossless(Pixels::Rgb(&samples), width as u32, height as u32).unwrap();
    assert_eq!(output.len(), photo);
}

#[test]
fn palette_context_work_is_bounded_by_dimensions_and_encoded_size() {
    // The eligibility predicate does not read the raster or palette contents.
    let eligible = |width, height, bytes, channels| {
        let image = super::Image {
            width,
            height,
            samples: &[],
            channels: 4,
        };
        let palette = super::Palette {
            channels,
            colors: Vec::new(),
            indices: Vec::new(),
        };
        image.palette_context_candidate(&palette, bytes)
    };
    assert!(eligible(64, 64, 1024, 3));
    assert!(!eligible(64, 64, 1023, 3));
    assert!(!eligible(63, 65, 1024, 3));
    assert!(eligible(1000, 1000, 62_500, 4));
    assert!(!eligible(1000, 1000, 62_499, 4));
    assert!(eligible(1000, 1000, 249_999, 4));
    assert!(!eligible(1000, 1000, 250_000, 4));
    assert!(eligible(1024, 64, 10_000, 4));
    assert!(!eligible(1025, 64, 10_000, 4));
    assert!(!eligible(1000, 1001, 100_000, 4));
}

#[test]
fn palette_context_competes_by_complete_file_size() {
    let (width, height) = (384, 384);
    let mut samples = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let radius = (x as i32 - 192).pow(2) + (y as i32 - 192).pow(2);
            samples.extend_from_slice(&[180, 73, 131, (20000 / (100 + radius / 64)) as u8]);
        }
    }
    let image = super::Image {
        width,
        height,
        samples: &samples,
        channels: 4,
    };
    let full = super::Palette::from_image(&image, 4).unwrap();
    let rgb = super::Palette::from_image(&image, 3).unwrap();
    let mut previous = image.encode(None, false, false);
    for palette in [&full, &rgb] {
        super::keep_smaller(&mut previous, image.encode(Some(palette), false, false));
        if palette.colors.len() > 16 {
            super::keep_smaller(&mut previous, image.encode(Some(palette), true, false));
        }
    }
    let mut expected = previous.clone();
    for palette in [&full, &rgb] {
        assert!(image.palette_context_candidate(palette, expected.len()));
        super::keep_smaller(&mut expected, super::photo::encode_palette(&image, palette));
    }
    assert!(expected.len() < previous.len());
    assert_eq!(
        encode_lossless(Pixels::Rgba(&samples), width as u32, height as u32).unwrap(),
        expected,
    );
}
