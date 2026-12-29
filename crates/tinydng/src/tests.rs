use super::*;
use crate::tiff::{
    DngFile, Endian, RawIfd, TagValue, COMP_NONE, PHOTO_BLACK_IS_ZERO, PHOTO_CFA,
    PHOTO_LINEAR_RAW, TAG_BITS_PER_SAMPLE, TAG_CFA_REPEAT_PATTERN_DIM, TAG_COMPRESSION,
    TAG_DNG_BACKWARD_VERSION, TAG_DNG_VERSION, TAG_HEIGHT, TAG_MAKE, TAG_MAKER_NOTE, TAG_MODEL,
    TAG_NEW_RAW_IMAGE_DIGEST, TAG_NEW_SUBFILE_TYPE, TAG_PHOTOMETRIC, TAG_PLANAR_CONFIG,
    TAG_PREDICTOR, TAG_PROFILE_GAIN_TABLE_MAP, TAG_RAW_IMAGE_DIGEST, TAG_ROWS_PER_STRIP,
    TAG_SAMPLES_PER_PIXEL, TAG_SAMPLE_FORMAT, TAG_TILE_LENGTH, TAG_TILE_WIDTH,
    TAG_UNIQUE_CAMERA_MODEL, TAG_WIDTH, TYPE_ASCII, TYPE_BYTE, TYPE_LONG, TYPE_RATIONAL,
    TYPE_SHORT, TYPE_SRATIONAL, TYPE_UNDEFINED,
};

fn tag_short(endian: Endian, id: u16, vals: &[u16]) -> TagValue {
    let mut data = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        data.extend_from_slice(&endian.short(v));
    }
    TagValue {
        id,
        kind: TYPE_SHORT,
        count: vals.len() as u32,
        data,
    }
}

fn tag_long(endian: Endian, id: u16, vals: &[u32]) -> TagValue {
    let mut data = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        data.extend_from_slice(&endian.long(v));
    }
    TagValue {
        id,
        kind: TYPE_LONG,
        count: vals.len() as u32,
        data,
    }
}

fn tag_ascii(id: u16, s: &str) -> TagValue {
    let mut data = s.as_bytes().to_vec();
    data.push(0);
    TagValue {
        id,
        kind: TYPE_ASCII,
        count: data.len() as u32,
        data,
    }
}

fn tag_srational(endian: Endian, id: u16, pairs: &[(i32, i32)]) -> TagValue {
    let mut data = Vec::with_capacity(pairs.len() * 8);
    for &(n, d) in pairs {
        data.extend_from_slice(&endian.long(n as u32));
        data.extend_from_slice(&endian.long(d as u32));
    }
    TagValue {
        id,
        kind: TYPE_SRATIONAL,
        count: pairs.len() as u32,
        data,
    }
}

fn tag_rational(endian: Endian, id: u16, pairs: &[(u32, u32)]) -> TagValue {
    let mut data = Vec::with_capacity(pairs.len() * 8);
    for &(n, d) in pairs {
        data.extend_from_slice(&endian.long(n));
        data.extend_from_slice(&endian.long(d));
    }
    TagValue {
        id,
        kind: TYPE_RATIONAL,
        count: pairs.len() as u32,
        data,
    }
}

/// Deterministic photographic Bayer CFA generator with realistic color scene + shot noise.
fn synthetic_bayer_scene(width: usize, height: usize, bits: u16) -> Vec<u16> {
    let max_val = ((1u32 << bits) - 1) as f64;
    let black = (max_val * 0.03) as i32;
    let mut samples = vec![0u16; width * height];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_noise = || -> i32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 33) as i32 & 0xFF) - 128;
        u >> 4 // ~ +/- 8 DN sensor read noise
    };
    for y in 0..height {
        let fy = y as f64 / height as f64;
        for x in 0..width {
            let fx = x as f64 / width as f64;
            // Smooth landscape sky-to-ground gradient + circular sun highlight + subtle texture.
            let sky = (1.0 - fy * 0.7).max(0.05);
            let dx = fx - 0.35;
            let dy = fy - 0.28;
            let sun = (-(dx * dx + dy * dy) * 35.0).exp() * 0.45;
            let wave = ((fx * 18.0).sin() * (fy * 14.0).cos()) * 0.04;
            let base_r = (sky * 0.45 + sun + wave).clamp(0.0, 0.92);
            let base_g = (sky * 0.62 + sun * 0.95 + wave * 0.8).clamp(0.0, 0.92);
            let base_b = (sky * 0.85 + sun * 0.65 - wave * 0.5).clamp(0.0, 0.92);

            let ch = match (y & 1, x & 1) {
                (0, 0) => base_r,
                (0, 1) | (1, 0) => base_g,
                _ => base_b,
            };
            let v = black + (ch * (max_val * 0.9)) as i32 + next_noise();
            samples[y * width + x] = v.clamp(0, max_val as i32) as u16;
        }
    }
    samples
}

/// Deterministic photographic 3-channel LinearRaw (Apple ProRAW-style) generator.
fn synthetic_proraw_linear_scene(width: usize, height: usize, bits: u16) -> Vec<u16> {
    let max_val = ((1u32 << bits) - 1) as f64;
    let mut samples = vec![0u16; width * height * 3];
    let mut rng: u64 = 0xA076_1D64_78BD_642F;
    let mut next_noise = || -> i32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((rng >> 33) as i32 & 0x7F) - 64) >> 4
    };
    for y in 0..height {
        let fy = y as f64 / height as f64;
        for x in 0..width {
            let fx = x as f64 / width as f64;
            let grad = (0.15 + 0.65 * (1.0 - fy) + 0.1 * (fx * 12.0).sin()).clamp(0.0, 0.95);
            let r = (grad * 0.92 * max_val) as i32 + next_noise();
            let g = (grad * 0.88 * max_val) as i32 + next_noise();
            let b = (grad * 0.78 * max_val) as i32 + next_noise();
            let i = (y * width + x) * 3;
            samples[i] = r.clamp(0, max_val as i32) as u16;
            samples[i + 1] = g.clamp(0, max_val as i32) as u16;
            samples[i + 2] = b.clamp(0, max_val as i32) as u16;
        }
    }
    samples
}

/// Build a valid, spec-compliant Bayer CFA DNG (with IFD0 + SubIFD0 + ExifIFD + ColorMatrix + AsShotNeutral).
fn build_bayer_dng(width: usize, height: usize, bits: u16, little: bool) -> Vec<u8> {
    let endian = Endian { little };
    let samples = synthetic_bayer_scene(width, height, bits);
    let raw_bytes = packed::pack_integer_samples(&samples, width, height, 1, bits, little).unwrap();
    let max_white = (1u32 << bits) - 1;

    let raw_subifd = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(endian, TAG_WIDTH, &[width as u32]),
            tag_long(endian, TAG_HEIGHT, &[height as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[bits]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[PHOTO_CFA as u16]),
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[1]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[height as u32]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            tag_short(endian, TAG_CFA_REPEAT_PATTERN_DIM, &[2, 2]),
            TagValue {
                id: 33422, // CFAPattern: RGGB
                kind: TYPE_BYTE,
                count: 4,
                data: vec![0, 1, 1, 2],
            },
            tag_short(endian, 50714, &[((max_white as f64) * 0.03) as u16]), // BlackLevel
            tag_long(endian, 50717, &[max_white]),                           // WhiteLevel
            tag_rational(endian, 50719, &[(0, 1), (0, 1)]),                  // DefaultCropOrigin
            tag_rational(endian, 50720, &[(width as u32, 1), (height as u32, 1)]), // DefaultCropSize
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![raw_bytes],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };

    let mut leica_mn = b"LEICA\0\0\0".to_vec();
    leica_mn.extend_from_slice(&endian.short(1)); // 1 entry
    leica_mn.extend_from_slice(&endian.short(0x0300)); // tag
    leica_mn.extend_from_slice(&endian.short(TYPE_SHORT));
    leica_mn.extend_from_slice(&endian.long(1));
    leica_mn.extend_from_slice(&endian.short(42));
    leica_mn.extend_from_slice(&[0, 0]);

    let exif = RawIfd {
        tags: vec![
            tag_rational(endian, 33434, &[(1, 250)]),  // ExposureTime
            tag_rational(endian, 33437, &[(28, 10)]),  // FNumber
            tag_short(endian, 34855, &[100]),          // ISOSpeedRatings
            TagValue {
                id: TAG_MAKER_NOTE,
                kind: TYPE_UNDEFINED,
                count: leica_mn.len() as u32,
                data: leica_mn,
            },
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: Vec::new(),
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: Some(64),
    };

    // Simple 16x12 RGB thumbnail in IFD0.
    let thumb_w = 16usize;
    let thumb_h = 12usize;
    let thumb_bytes = vec![128u8; thumb_w * thumb_h * 3];

    let ifd0 = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[1]),
            tag_long(endian, TAG_WIDTH, &[thumb_w as u32]),
            tag_long(endian, TAG_HEIGHT, &[thumb_h as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[8, 8, 8]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[2]),
            tag_ascii(TAG_MAKE, "Leica Camera AG"),
            tag_ascii(TAG_MODEL, "LEICA Q3"),
            tag_short(endian, 274, &[1]), // Orientation
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[thumb_h as u32]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            TagValue {
                id: TAG_DNG_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 4, 0, 0],
            },
            TagValue {
                id: TAG_DNG_BACKWARD_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 4, 0, 0],
            },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "LEICA Q3"),
            // Standard D65 ColorMatrix1 (sRGB-like)
            tag_srational(
                endian,
                50721,
                &[
                    (6722, 10000),
                    (-635, 10000),
                    (-963, 10000),
                    (-4287, 10000),
                    (12460, 10000),
                    (2028, 10000),
                    (-908, 10000),
                    (2162, 10000),
                    (5668, 10000),
                ],
            ),
            tag_rational(endian, 50728, &[(4720, 10000), (10000, 10000), (6310, 10000)]), // AsShotNeutral
            tag_short(endian, 50778, &[21]), // CalibrationIlluminant1 = D65
        ],
        sub_ifds: vec![raw_subifd],
        exif_ifd: Some(Box::new(exif)),
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![thumb_bytes],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };

    DngFile {
        endian,
        ifds: vec![ifd0],
    }
    .serialize()
    .unwrap()
}

/// Build an Apple ProRAW-style LinearRaw DNG (12-bit 3-channel tiled LinearRaw + ProfileGainTableMap
/// + Apple MakerNote + auxiliary 8-bit HDR Gain Map SubIFD).
fn build_apple_proraw_dng(width: usize, height: usize, bits: u16) -> Vec<u8> {
    let endian = Endian { little: true };
    let samples = synthetic_proraw_linear_scene(width, height, bits);
    let tile_w = 256usize.min(width);
    let tile_h = 256usize.min(height);
    let tx_cnt = width.div_ceil(tile_w);
    let ty_cnt = height.div_ceil(tile_h);
    let mut tiles = Vec::with_capacity(tx_cnt * ty_cnt);
    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            let mut tile_samples = vec![0u16; tile_w * tile_h * 3];
            for r in 0..tile_h {
                let sy = (ty * tile_h + r).min(height - 1);
                for c in 0..tile_w {
                    let sx = (tx * tile_w + c).min(width - 1);
                    let s = (sy * width + sx) * 3;
                    let d = (r * tile_w + c) * 3;
                    tile_samples[d..d + 3].copy_from_slice(&samples[s..s + 3]);
                }
            }
            // Start with uncompressed tiles (or naive P1 LJPEG).
            let raw = packed::pack_integer_samples(&tile_samples, tile_w, tile_h, 3, bits, true).unwrap();
            tiles.push(raw);
        }
    }

    let linear_subifd = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(endian, TAG_WIDTH, &[width as u32]),
            tag_long(endian, TAG_HEIGHT, &[height as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[bits, bits, bits]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[PHOTO_LINEAR_RAW as u16]),
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            tag_long(endian, TAG_TILE_WIDTH, &[tile_w as u32]),
            tag_long(endian, TAG_TILE_LENGTH, &[tile_h as u32]),
            tag_short(endian, 50714, &[0, 0, 0]),
            tag_long(endian, 50717, &[(1 << bits) - 1, (1 << bits) - 1, (1 << bits) - 1]),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: tiles,
        jpeg_interchange: None,
        tiled: true,
        maker_note_offset: None,
    };

    // Auxiliary Apple HDR Gain Map SubIFD (8-bit grayscale smooth gradient).
    let gm_w = (width / 2).max(16);
    let gm_h = (height / 2).max(16);
    let mut gm = Vec::with_capacity(gm_w * gm_h);
    for y in 0..gm_h {
        for x in 0..gm_w {
            gm.push(((x * 120 / gm_w + y * 100 / gm_h) as u8).min(255));
        }
    }
    let gainmap_subifd = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[0x10001]),
            tag_long(endian, TAG_WIDTH, &[gm_w as u32]),
            tag_long(endian, TAG_HEIGHT, &[gm_h as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[8]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[PHOTO_BLACK_IS_ZERO as u16]),
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[1]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[gm_h as u32]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            tag_ascii(52526, "urn:com:apple:photo:2020:aux:hdrgainmap"),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![gm],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };

    let exif = RawIfd {
        tags: vec![
            TagValue {
                id: TAG_MAKER_NOTE,
                kind: TYPE_UNDEFINED,
                count: 20,
                data: b"Apple iOS\0\x00\x01MM\x00\x01\x00\x00\x00\x00".to_vec(),
            },
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: Vec::new(),
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: Some(64),
    };

    let ifd0 = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[1]),
            tag_long(endian, TAG_WIDTH, &[16]),
            tag_long(endian, TAG_HEIGHT, &[12]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[8, 8, 8]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[2]),
            tag_ascii(TAG_MAKE, "Apple"),
            tag_ascii(TAG_MODEL, "iPhone 16 Pro"),
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[12]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            TagValue {
                id: TAG_DNG_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 6, 0, 0],
            },
            TagValue {
                id: TAG_DNG_BACKWARD_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 4, 0, 0],
            },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "iPhone 16 Pro back triple camera 6.765mm f/1.78"),
            tag_srational(
                endian,
                50721,
                &[
                    (10000, 10000), (0, 10000), (0, 10000),
                    (0, 10000), (10000, 10000), (0, 10000),
                    (0, 10000), (0, 10000), (10000, 10000),
                ],
            ),
            tag_rational(endian, 50728, &[(1, 1), (1, 1), (1, 1)]),
            TagValue {
                id: TAG_PROFILE_GAIN_TABLE_MAP,
                kind: TYPE_UNDEFINED,
                count: 16,
                data: vec![0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
            },
        ],
        sub_ifds: vec![linear_subifd, gainmap_subifd],
        exif_ifd: Some(Box::new(exif)),
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![vec![64u8; 16 * 12 * 3]],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };

    DngFile {
        endian,
        ifds: vec![ifd0],
    }
    .serialize()
    .unwrap()
}

/// Build a 32-bit floating-point HDR LinearRaw DNG (Lightroom/Photoshop HDR Merge style).
fn build_float32_hdr_dng(width: usize, height: usize) -> Vec<u8> {
    let endian = Endian { little: true };
    let mut float_bytes = Vec::with_capacity(width * height * 3 * 4);
    for y in 0..height {
        let fy = y as f32 / height as f32;
        for x in 0..width {
            let fx = x as f32 / width as f32;
            let r = 0.1 + 1.5 * fx * (1.0 - fy * 0.5);
            let g = 0.08 + 1.2 * (1.0 - fy);
            let b = 0.05 + 0.9 * fy + 0.3 * fx;
            float_bytes.extend_from_slice(&r.to_le_bytes());
            float_bytes.extend_from_slice(&g.to_le_bytes());
            float_bytes.extend_from_slice(&b.to_le_bytes());
        }
    }
    let ifd0 = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(endian, TAG_WIDTH, &[width as u32]),
            tag_long(endian, TAG_HEIGHT, &[height as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[32, 32, 32]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[PHOTO_LINEAR_RAW as u16]),
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[height as u32]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            tag_short(endian, TAG_SAMPLE_FORMAT, &[3, 3, 3]), // IEEE float
            TagValue {
                id: TAG_DNG_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 4, 0, 0],
            },
            TagValue {
                id: TAG_DNG_BACKWARD_VERSION,
                kind: TYPE_BYTE,
                count: 4,
                data: vec![1, 4, 0, 0],
            },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "HDR Merge DNG"),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![float_bytes],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    DngFile {
        endian,
        ifds: vec![ifd0],
    }
    .serialize()
    .unwrap()
}

#[test]
fn ljpeg_sof3_roundtrip_all_bit_depths_and_edge_cases() {
    // Includes 16-bit full range with -32768 / +32768 wrap edge case (SSSS = 16)!
    let samples_16: Vec<u16> = (0..64 * 64)
        .map(|i| match i % 7 {
            0 => 0,
            1 => 32768,
            2 => 65535,
            3 => 32767,
            _ => ((i * 997) & 0xFFFF) as u16,
        })
        .collect();
    let encoded = ljpeg::encode_optimal(&samples_16, 64, 64, 1, 16).unwrap();
    assert!(ljpeg::is_lossless_jpeg(&encoded));
    let decoded = ljpeg::decode(&encoded).unwrap();
    assert_eq!(decoded.samples, samples_16);
    assert_eq!(decoded.precision, 16);

    // 12-bit Bayer CFA 2x2 layout round-trip.
    let bayer = synthetic_bayer_scene(128, 96, 12);
    let enc_bayer = ljpeg::encode_dng_tile(&bayer, 128, 96, 1, 12, true).unwrap();
    let dec_bayer = ljpeg::decode(&enc_bayer).unwrap();
    assert_eq!(dec_bayer.samples, bayer);
    // Should achieve strong compression (< 50% of 16-bit uncompressed size).
    assert!(enc_bayer.len() < bayer.len(), "expected < 50% ratio, got {} vs {}", enc_bayer.len(), bayer.len() * 2);

    // 14-bit 3-channel LinearRaw (Apple ProRAW) round-trip.
    let linear = synthetic_proraw_linear_scene(96, 64, 14);
    let enc_lin = ljpeg::encode_dng_tile(&linear, 96, 64, 3, 14, false).unwrap();
    let dec_lin = ljpeg::decode(&enc_lin).unwrap();
    assert_eq!(dec_lin.samples, linear);
}

#[test]
fn dng_bayer_12bit_14bit_16bit_lossless_roundtrip_and_metadata() {
    for (bits, little) in [(12, true), (14, true), (16, true), (14, false)] {
        let input = build_bayer_dng(256, 192, bits, little);
        assert!(is_dng(&input));
        let info = inspect_dng(&input).unwrap();
        assert_eq!(info.width, 256);
        assert_eq!(info.height, 192);
        assert_eq!(info.bits_per_sample, bits);
        assert_eq!(info.photometric, PHOTO_CFA);

        // Compatible mode (SOF3)
        let out = recompress_dng(&input, DngOptions::default())
            .unwrap()
            .expect("uncompressed Bayer DNG must compress significantly");
        assert_eq!(out.codec, DngCodec::LosslessJpeg);
        assert!(out.bytes.len() < input.len() * 65 / 100);
        assert!(verify_dng_samples(&input, &out.bytes).unwrap());

        // Re-running on already-compressed DNG should be idempotent (Ok(None) or strictly smaller).
        let second = recompress_dng(&out.bytes, DngOptions::default()).unwrap();
        if let Some(s) = second {
            assert!(s.bytes.len() < out.bytes.len());
            assert!(verify_dng_samples(&input, &s.bytes).unwrap());
        }

        // Modern DNG 1.7 JXL mode
        #[cfg(feature = "jxl")]
        {
            let jxl_out = recompress_dng(
                &input,
                DngOptions {
                    mode: DngCompressionMode::ModernJxl,
                    allow_retile: true,
                },
            )
            .unwrap()
            .expect("modern DNG mode must compress");
            assert!(jxl_out.bytes.len() < input.len() * 65 / 100);
            assert!(verify_dng_samples(&input, &jxl_out.bytes).unwrap());
        }
    }
}

#[test]
fn apple_proraw_linear_raw_preserves_gainmap_and_makernote() {
    let input = build_apple_proraw_dng(256, 192, 12);
    let info = inspect_dng(&input).unwrap();
    assert!(info.is_apple_proraw);
    assert_eq!(info.photometric, PHOTO_LINEAR_RAW);
    assert_eq!(info.samples_per_pixel, 3);
    assert_eq!(info.sub_ifd_count, 2);

    let out = recompress_dng(&input, DngOptions::default())
        .unwrap()
        .expect("ProRAW DNG must compress");
    assert!(out.bytes.len() < input.len() * 60 / 100);
    // Tiny uncompressed 8-bit RGB IFD0 thumbnail is preserved verbatim for viewer compatibility;
    // LinearRaw SubIFD + HDR GainMap SubIFD are recompressed.
    assert_eq!(out.ifds_recompressed, 2);
    assert!(verify_dng_samples(&input, &out.bytes).unwrap());

    // Confirm Apple ProfileGainTableMap, IFD0 thumbnail, & Apple iOS MakerNote survived verbatim.
    let parsed = DngFile::parse(&out.bytes).unwrap();
    assert_eq!(
        parsed.ifds[0].int(TAG_COMPRESSION, parsed.endian, 0),
        COMP_NONE
    );
    assert!(parsed.ifds[0].tag(TAG_PROFILE_GAIN_TABLE_MAP).is_some());
    let mn = parsed.ifds[0]
        .exif_ifd
        .as_ref()
        .unwrap()
        .tag(TAG_MAKER_NOTE)
        .unwrap();
    assert!(mn.data.starts_with(b"Apple iOS\0"));

    // Also test Modern DNG 1.7 JXL on Apple ProRAW!
    #[cfg(feature = "jxl")]
    {
        let jxl_out = recompress_dng(
            &input,
            DngOptions {
                mode: DngCompressionMode::ModernJxl,
                allow_retile: true,
            },
        )
        .unwrap()
        .expect("ProRAW JXL DNG must compress");
        assert!(verify_dng_samples(&input, &jxl_out.bytes).unwrap());
        // With YCoCg RCT + Gradient + rANS, JXL should beat or rival SOF3 on 3-channel LinearRaw!
        assert!(
            jxl_out.bytes.len() <= out.bytes.len(),
            "ModernJxl ({}) should be <= Compatible SOF3 ({})",
            jxl_out.bytes.len(),
            out.bytes.len()
        );
    }
}

#[test]
fn float32_hdr_dng_compresses_losslessly_with_predictor3() {
    let input = build_float32_hdr_dng(128, 96);
    let info = inspect_dng(&input).unwrap();
    assert!(info.is_float);
    assert_eq!(info.bits_per_sample, 32);

    let out = recompress_dng(&input, DngOptions::default())
        .unwrap()
        .expect("float32 HDR DNG must compress with Deflate+Predictor3");
    assert_eq!(out.codec, DngCodec::Deflate);
    assert!(out.bytes.len() < input.len() * 60 / 100);
    assert!(verify_dng_samples(&input, &out.bytes).unwrap());
}

#[test]
fn absolute_offset_makernote_is_pinned_at_exact_original_offset() {
    let mut doc = DngFile::parse(&build_bayer_dng(128, 96, 12, true)).unwrap();
    let mn_payload = b"Ricoh\0\0\0\x00\x01\x00\x01\x00\x02\x00\x00\x00\x04Rdc\0".to_vec();
    let exif = doc.ifds[0].exif_ifd.as_mut().unwrap();
    exif.maker_note_offset = Some(128);
    exif.set_tag(TagValue {
        id: TAG_MAKER_NOTE,
        kind: TYPE_UNDEFINED,
        count: mn_payload.len() as u32,
        data: mn_payload.clone(),
    });
    let input = doc.serialize().unwrap();

    let out = recompress_dng(&input, DngOptions::default())
        .unwrap()
        .expect("DNG with pinnable absolute-offset MakerNote must compress");
    assert!(verify_dng_samples(&input, &out.bytes).unwrap());

    let reparsed = DngFile::parse(&out.bytes).unwrap();
    let out_exif = reparsed.ifds[0].exif_ifd.as_ref().unwrap();
    assert_eq!(out_exif.maker_note_offset, Some(128));
    assert_eq!(out.bytes[128..128 + mn_payload.len()], mn_payload[..]);
}

#[test]
fn far_unknown_makernote_is_declined_safely() {
    // Place an unknown MakerNote past the 2 MiB pin ceiling so it must be safely declined.
    let mut doc = DngFile::parse(&build_bayer_dng(64, 64, 12, true)).unwrap();
    // Append a 2.1 MiB dummy tag to IFD0 so a subsequent serialize puts MakerNote > 2 MiB if
    // unpinned; easier: patch an input file directly where EXIF MakerNote sits past 2 MiB.
    doc.ifds[0].exif_ifd.as_mut().unwrap().set_tag(TagValue {
        id: TAG_MAKER_NOTE,
        kind: TYPE_UNDEFINED,
        count: 16,
        data: b"Apple iOS\0\x00\x01MM\x00\x00".to_vec(),
    });
    let mut input = doc.serialize().unwrap();
    let pad_start = input.len().max(2 * 1024 * 1024 + 64);
    input.resize(pad_start, 0);
    let far_offset = input.len() as u32;
    let unknown_mn = [0x01u8, 0x02, 0x03, 0x04, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    input.extend_from_slice(&unknown_mn);
    // Patch the MakerNote tag value offset in the little-endian EXIF IFD.
    let marker = [0x7cu8, 0x92, 0x07, 0x00, 0x10, 0x00, 0x00, 0x00];
    let pos = input
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("MakerNote IFD entry");
    input[pos + 8..pos + 12].copy_from_slice(&far_offset.to_le_bytes());

    let res = recompress_dng(&input, DngOptions::default());
    assert!(matches!(res, Err(Error::Unsupported(_))));
}

#[test]
fn dng_digest_preserves_raw_image_digest_and_drops_stale_new_raw_image_digest() {
    let mut doc = DngFile::parse(&build_bayer_dng(128, 96, 14, true)).unwrap();
    let raw_digest = [0x11u8; 16].to_vec();
    let new_raw_digest = [0x22u8; 16].to_vec();
    doc.ifds[0].set_tag(TagValue {
        id: TAG_RAW_IMAGE_DIGEST,
        kind: TYPE_BYTE,
        count: 16,
        data: raw_digest.clone(),
    });
    doc.ifds[0].set_tag(TagValue {
        id: TAG_NEW_RAW_IMAGE_DIGEST,
        kind: TYPE_BYTE,
        count: 16,
        data: new_raw_digest,
    });
    let input = doc.serialize().unwrap();

    let out = recompress_dng(&input, DngOptions::default())
        .unwrap()
        .expect("Bayer DNG with digests must compress");
    assert!(verify_dng_samples(&input, &out.bytes).unwrap());

    let parsed = DngFile::parse(&out.bytes).unwrap();
    assert_eq!(
        parsed.ifds[0].tag(TAG_RAW_IMAGE_DIGEST).map(|t| t.data.as_slice()),
        Some(raw_digest.as_slice()),
        "pixel-order RawImageDigest (50972) stays valid and must be preserved"
    );
    assert!(
        parsed.ifds[0].tag(TAG_NEW_RAW_IMAGE_DIGEST).is_none(),
        "stale block-dependent NewRawImageDigest (51111) must be cleared after recompression"
    );
}

#[test]
fn float32_cfa_dng_races_2x_predictor_34894_losslessly() {
    // Floating-point Bayer CFA DNG (strong 2x horizontal correlation across RGGB phases).
    let endian = Endian { little: true };
    let (w, h) = (128usize, 96usize);
    let mut float_bytes = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let base = match (y & 1, x & 1) {
                (0, 0) => 0.15 + 0.6 * fx,
                (1, 1) => 0.85 - 0.5 * fy,
                _ => 0.45 + 0.3 * fx * (1.0 - fy),
            };
            float_bytes.extend_from_slice(&base.to_le_bytes());
        }
    }
    let ifd0 = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(endian, TAG_WIDTH, &[w as u32]),
            tag_long(endian, TAG_HEIGHT, &[h as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[32]),
            tag_short(endian, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[PHOTO_CFA as u16]),
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[1]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[h as u32]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            tag_short(endian, TAG_SAMPLE_FORMAT, &[3]),
            tag_short(endian, TAG_CFA_REPEAT_PATTERN_DIM, &[2, 2]),
            TagValue { id: 33422, kind: TYPE_BYTE, count: 4, data: vec![0, 1, 1, 2] },
            TagValue { id: TAG_DNG_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            TagValue { id: TAG_DNG_BACKWARD_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "Float Bayer DNG"),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![float_bytes],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    let input = DngFile { endian, ifds: vec![ifd0] }.serialize().unwrap();

    let out = recompress_dng(&input, DngOptions::default())
        .unwrap()
        .expect("float32 CFA DNG must compress");
    assert_eq!(out.codec, DngCodec::Deflate);
    assert!(out.bytes.len() < input.len() * 50 / 100);
    assert!(verify_dng_samples(&input, &out.bytes).unwrap());

    let parsed = DngFile::parse(&out.bytes).unwrap();
    let pred = parsed.ifds[0].int(TAG_PREDICTOR, parsed.endian, 1);
    assert_eq!(pred, 34894, "expected 2x floating-point predictor (34894) to win on Bayer float CFA");
}

#[test]
fn embedded_jpeg_preview_subifd_is_losslessly_huffman_verified() {
    // Build a DNG carrying a baseline JPEG preview SubIFD (Photometric=6 YCbCr, Compression=7,
    // non-SOF3) and confirm recompression actually reaches and shrinks the preview losslessly,
    // preserving identical quantized DCT coefficients and passing verify_dng_samples.
    let w = 256usize;
    let h = 256usize;
    let linear = synthetic_proraw_linear_scene(w, h, 8);
    let rgb: Vec<u8> = linear.into_iter().map(|v| v as u8).collect();
    let mut jpeg_preview = tinyjpeg::encode(
        tinyjpeg::Raster {
            width: w as u32,
            height: h as u32,
            pixels: tinyjpeg::Pixels::Rgb8(&rgb),
        },
        &tinyjpeg::Options {
            quality: 90,
            sampling: tinyjpeg::Sampling::Yuv420,
        },
    )
    .unwrap();
    // Insert valid ITU-T T.81 §B.1.1.2 0xFF marker fill bytes before DQT so the baseline
    // preview has guaranteed reclaimable overhead for `tinyjpeg::Jpeg::recompress()`.
    jpeg_preview.splice(2..2, [0xFFu8; 32]);
    let before_preview_len = jpeg_preview.len();

    let mut doc = DngFile::parse(&build_bayer_dng(128, 96, 12, true)).unwrap();
    let endian = doc.endian;
    let preview_ifd = RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[1]),
            tag_long(endian, TAG_WIDTH, &[w as u32]),
            tag_long(endian, TAG_HEIGHT, &[h as u32]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[8, 8, 8]),
            tag_short(endian, TAG_COMPRESSION, &[crate::tiff::COMP_JPEG as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[6]), // YCbCr
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[h as u32]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![jpeg_preview],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    doc.ifds[0].sub_ifds.push(preview_ifd);
    let input = doc.serialize().unwrap();

    let out = recompress_dng(&input, DngOptions::default())
        .unwrap()
        .expect("DNG with JPEG preview SubIFD must compress");
    assert!(verify_dng_samples(&input, &out.bytes).unwrap());

    let parsed_out = DngFile::parse(&out.bytes).unwrap();
    let after_preview_len = parsed_out.ifds[0].sub_ifds[1].blocks[0].len();
    assert!(
        after_preview_len < before_preview_len,
        "expected YCbCr JPEG preview SubIFD to shrink losslessly ({after_preview_len} vs {before_preview_len})"
    );
}

#[test]
fn escaping_makernote_offset_is_declined_safely() {
    // Construct a Ricoh MakerNote whose IFD entry points outside [mn_off .. mn_off + len].
    // Pinning the MakerNote alone would leave a dangling pointer, so tinydng must decline.
    let mut doc = DngFile::parse(&build_bayer_dng(64, 64, 12, true)).unwrap();
    let mut escaping = b"Ricoh\0\0\0".to_vec();
    escaping.extend_from_slice(&1u16.to_be_bytes()); // 1 entry
    escaping.extend_from_slice(&0x0001u16.to_be_bytes()); // tag
    escaping.extend_from_slice(&2u16.to_be_bytes()); // ASCII
    escaping.extend_from_slice(&16u32.to_be_bytes()); // >4 bytes out-of-line
    escaping.extend_from_slice(&99_999u32.to_be_bytes()); // escapes MakerNote payload!

    let exif = doc.ifds[0].exif_ifd.as_mut().unwrap();
    exif.maker_note_offset = Some(128);
    exif.set_tag(TagValue {
        id: TAG_MAKER_NOTE,
        kind: TYPE_UNDEFINED,
        count: escaping.len() as u32,
        data: escaping,
    });
    // Serialize should refuse directly because collect_pinned_makernotes validates containment.
    let res = doc.serialize();
    assert!(matches!(res, Err(Error::Unsupported(_))));
}

#[test]
fn ljpeg_decode_bounded_rejects_oversized_sof3_header() {
    // Minimal crafted SOF3 + DHT + SOS stream declaring 65535 x 65535 x 4 samples (~17B samples).
    let mut crafted = Vec::new();
    crafted.extend_from_slice(&[0xFF, 0xD8]); // SOI
    // SOF3: len=20 (8 + 4*3), precision=12, H=65535, W=65535, Nf=4
    crafted.extend_from_slice(&[0xFF, 0xC3, 0x00, 20, 12, 0xFF, 0xFF, 0xFF, 0xFF, 4]);
    for id in 1u8..=4 {
        crafted.extend_from_slice(&[id, 0x11, 0]);
    }
    // Minimal valid DHT table 0 (1 code of length 1 for symbol 0)
    crafted.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
    crafted.push(1);
    crafted.extend_from_slice(&[0u8; 15]);
    crafted.push(0);
    // SOS: len=14 (6 + 4*2), Ns=4, predictor=1
    crafted.extend_from_slice(&[0xFF, 0xDA, 0x00, 14, 4]);
    for id in 1u8..=4 {
        crafted.extend_from_slice(&[id, 0x00]);
    }
    crafted.extend_from_slice(&[1, 0, 0]); // Ss=1, Se=0, AhAl=0
    crafted.extend_from_slice(&[0xFF, 0xD9]);

    let res = ljpeg::decode_bounded(&crafted, 1_000_000);
    assert!(matches!(res, Err(Error::Invalid(_))));
}

#[test]
fn apple_proraw_lossy_jpeg_semantic_mask_subifd_34892_verifies_cleanly() {
    // Mirrors real iPhone 12/14/16 Pro Apple ProRAW layout:
    // IFD0 = 8-bit YCbCr JPEG preview, SubIFD0 = 12-bit 3ch LinearRaw + ProfileGainTableMap,
    // SubIFD1 = 8-bit 1ch Semantic Mask (Photometric=52527, Compression=34892 Lossy JPEG).
    let mut mask_gray = vec![0u8; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            mask_gray[y * 64 + x] = if y < 32 { 240 } else { 16 };
        }
    }
    let mut mask_jpeg = tinyjpeg::encode(
        tinyjpeg::Raster {
            width: 64,
            height: 64,
            pixels: tinyjpeg::Pixels::Gray8(&mask_gray),
        },
        &tinyjpeg::Options {
            quality: 85,
            sampling: tinyjpeg::Sampling::Yuv420,
        },
    )
    .unwrap();
    mask_jpeg.splice(2..2, [0xFFu8; 32]);
    let before_mask_len = mask_jpeg.len();

    let mut doc = DngFile::parse(&build_apple_proraw_dng(128, 96, 12)).unwrap();
    let endian = doc.endian;
    // Move ProfileGainTableMap onto SubIFD0 as real iOS ProRAW writes it.
    if let Some(pgtm) = doc.ifds[0].tag(TAG_PROFILE_GAIN_TABLE_MAP).cloned() {
        doc.ifds[0].remove_tag(TAG_PROFILE_GAIN_TABLE_MAP);
        doc.ifds[0].sub_ifds[0].set_tag(pgtm);
    }
    doc.ifds[0].sub_ifds.push(RawIfd {
        tags: vec![
            tag_long(endian, TAG_NEW_SUBFILE_TYPE, &[0x10004]),
            tag_long(endian, TAG_WIDTH, &[64]),
            tag_long(endian, TAG_HEIGHT, &[64]),
            tag_short(endian, TAG_BITS_PER_SAMPLE, &[8]),
            tag_short(endian, TAG_COMPRESSION, &[crate::tiff::COMP_LOSSY_JPEG as u16]),
            tag_short(endian, TAG_PHOTOMETRIC, &[52527]), // Semantic Mask
            tag_short(endian, TAG_SAMPLES_PER_PIXEL, &[1]),
            tag_long(endian, TAG_ROWS_PER_STRIP, &[64]),
            tag_short(endian, TAG_PLANAR_CONFIG, &[1]),
            tag_ascii(52526, "urn:com:apple:photo:2020:aux:semanticskymatte"),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![mask_jpeg],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    });
    let input = doc.serialize().unwrap();

    let info = inspect_dng(&input).unwrap();
    assert!(info.is_apple_proraw);

    for mode in [DngCompressionMode::Compatible, DngCompressionMode::ModernJxl] {
        let out = recompress_dng(&input, DngOptions { mode, allow_retile: true })
            .unwrap()
            .expect("ProRAW with Semantic Mask SubIFD 34892 must compress");
        assert!(verify_dng_samples(&input, &out.bytes).unwrap());
        let parsed_out = DngFile::parse(&out.bytes).unwrap();
        let after_mask_len = parsed_out.ifds[0].sub_ifds[2].blocks[0].len();
        assert!(
            after_mask_len < before_mask_len,
            "expected ProRAW Semantic Mask 34892 SubIFD to shrink losslessly ({after_mask_len} vs {before_mask_len})"
        );
    }
}
