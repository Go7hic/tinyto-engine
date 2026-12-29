//! Verification fixture emitter & open-source compression comparison benchmark for `tinydng`.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use tinydng::tiff::{
    DngFile, Endian, RawIfd, TagValue, COMP_NONE, PHOTO_BLACK_IS_ZERO, PHOTO_CFA,
    PHOTO_LINEAR_RAW, TAG_BITS_PER_SAMPLE, TAG_CFA_REPEAT_PATTERN_DIM, TAG_COMPRESSION,
    TAG_DNG_BACKWARD_VERSION, TAG_DNG_VERSION, TAG_HEIGHT, TAG_MAKE, TAG_MAKER_NOTE, TAG_MODEL,
    TAG_NEW_SUBFILE_TYPE, TAG_PHOTOMETRIC, TAG_PLANAR_CONFIG, TAG_ROWS_PER_STRIP,
    TAG_SAMPLES_PER_PIXEL, TAG_SAMPLE_FORMAT, TAG_TILE_LENGTH, TAG_TILE_WIDTH,
    TAG_UNIQUE_CAMERA_MODEL, TAG_WIDTH, TYPE_ASCII, TYPE_BYTE, TYPE_LONG, TYPE_RATIONAL,
    TYPE_SHORT, TYPE_SRATIONAL, TYPE_UNDEFINED,
};
use tinydng::{
    packed, recompress_dng, verify_dng_samples, DngCompressionMode, DngOptions,
};

fn tag_short(e: Endian, id: u16, vals: &[u16]) -> TagValue {
    let mut d = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        d.extend_from_slice(&e.short(v));
    }
    TagValue { id, kind: TYPE_SHORT, count: vals.len() as u32, data: d }
}

fn tag_long(e: Endian, id: u16, vals: &[u32]) -> TagValue {
    let mut d = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        d.extend_from_slice(&e.long(v));
    }
    TagValue { id, kind: TYPE_LONG, count: vals.len() as u32, data: d }
}

fn tag_ascii(id: u16, s: &str) -> TagValue {
    let mut d = s.as_bytes().to_vec();
    d.push(0);
    TagValue { id, kind: TYPE_ASCII, count: d.len() as u32, data: d }
}

fn tag_srational(e: Endian, id: u16, pairs: &[(i32, i32)]) -> TagValue {
    let mut d = Vec::with_capacity(pairs.len() * 8);
    for &(n, den) in pairs {
        d.extend_from_slice(&e.long(n as u32));
        d.extend_from_slice(&e.long(den as u32));
    }
    TagValue { id, kind: TYPE_SRATIONAL, count: pairs.len() as u32, data: d }
}

fn tag_rational(e: Endian, id: u16, pairs: &[(u32, u32)]) -> TagValue {
    let mut d = Vec::with_capacity(pairs.len() * 8);
    for &(n, den) in pairs {
        d.extend_from_slice(&e.long(n));
        d.extend_from_slice(&e.long(den));
    }
    TagValue { id, kind: TYPE_RATIONAL, count: pairs.len() as u32, data: d }
}

fn make_bayer_scene(w: usize, h: usize, bits: u16) -> Vec<u16> {
    let max_v = ((1u32 << bits) - 1) as f64;
    let black = (max_v * 0.03) as i32;
    let mut out = vec![0u16; w * h];
    let mut rng: u64 = 0x517C_C1B7_2722_0A95;
    let mut noise = || -> i32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // Realistic photographic ISO 100-400 shot + read noise (~ +/- 16 DN on 14-bit).
        let a = ((rng >> 33) as i32 & 0xFF) - 128;
        let b = ((rng >> 41) as i32 & 0xFF) - 128;
        (a + b) >> 4
    };
    for y in 0..h {
        let fy = y as f64 / h as f64;
        for x in 0..w {
            let fx = x as f64 / w as f64;
            let horizon = 0.55 + 0.04 * (fx * 9.0).sin() + 0.02 * (fx * 27.0).cos();
            let (r, g, b) = if fy < horizon {
                let sky = 0.35 + 0.45 * (1.0 - fy / horizon);
                let dx = fx - 0.32;
                let dy = fy - 0.24;
                let sun = (-(dx * dx + dy * dy) * 45.0).exp() * 0.4;
                (sky * 0.55 + sun, sky * 0.72 + sun * 0.95, sky * 0.92 + sun * 0.65)
            } else {
                let ground = 0.22 + 0.15 * ((fx * 42.0).sin() * (fy * 38.0).cos()).abs();
                (ground * 0.65, ground * 0.85, ground * 0.45)
            };
            let ch = match (y & 1, x & 1) {
                (0, 0) => r,
                (0, 1) | (1, 0) => g,
                _ => b,
            };
            let val = black + (ch.clamp(0.0, 0.92) * max_v * 0.92) as i32 + noise();
            out[y * w + x] = val.clamp(0, max_v as i32) as u16;
        }
    }
    out
}

fn make_proraw_scene(w: usize, h: usize, bits: u16) -> Vec<u16> {
    let max_v = ((1u32 << bits) - 1) as f64;
    let mut out = vec![0u16; w * h * 3];
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let mut noise = || -> i32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((rng >> 33) as i32 & 0x7F) - 64) >> 4
    };
    for y in 0..h {
        let fy = y as f64 / h as f64;
        for x in 0..w {
            let fx = x as f64 / w as f64;
            let lum = (0.12 + 0.62 * (1.0 - fy) + 0.14 * (fx * 11.0).sin() * (fy * 7.0).cos()).clamp(0.02, 0.94);
            let i = (y * w + x) * 3;
            out[i] = ((lum * 0.95 * max_v) as i32 + noise()).clamp(0, max_v as i32) as u16;
            out[i + 1] = ((lum * 0.89 * max_v) as i32 + noise()).clamp(0, max_v as i32) as u16;
            out[i + 2] = ((lum * 0.78 * max_v) as i32 + noise()).clamp(0, max_v as i32) as u16;
        }
    }
    out
}

fn build_bayer_dng(w: usize, h: usize, bits: u16) -> Vec<u8> {
    let e = Endian { little: true };
    let samples = make_bayer_scene(w, h, bits);
    let raw = packed::pack_integer_samples(&samples, w, h, 1, bits, true).unwrap();
    let max_w = (1u32 << bits) - 1;
    let sub = RawIfd {
        tags: vec![
            tag_long(e, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(e, TAG_WIDTH, &[w as u32]),
            tag_long(e, TAG_HEIGHT, &[h as u32]),
            tag_short(e, TAG_BITS_PER_SAMPLE, &[bits]),
            tag_short(e, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(e, TAG_PHOTOMETRIC, &[PHOTO_CFA as u16]),
            tag_short(e, TAG_SAMPLES_PER_PIXEL, &[1]),
            tag_long(e, TAG_ROWS_PER_STRIP, &[h as u32]),
            tag_short(e, TAG_PLANAR_CONFIG, &[1]),
            tag_short(e, TAG_CFA_REPEAT_PATTERN_DIM, &[2, 2]),
            TagValue { id: 33422, kind: TYPE_BYTE, count: 4, data: vec![0, 1, 1, 2] },
            tag_short(e, 50714, &[((max_w as f64) * 0.03) as u16]),
            tag_long(e, 50717, &[max_w]),
            tag_rational(e, 50719, &[(0, 1), (0, 1)]),
            tag_rational(e, 50720, &[(w as u32, 1), (h as u32, 1)]),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![raw],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    let ifd0 = RawIfd {
        tags: vec![
            tag_long(e, TAG_NEW_SUBFILE_TYPE, &[1]),
            tag_long(e, TAG_WIDTH, &[16]),
            tag_long(e, TAG_HEIGHT, &[12]),
            tag_short(e, TAG_BITS_PER_SAMPLE, &[8, 8, 8]),
            tag_short(e, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(e, TAG_PHOTOMETRIC, &[2]),
            tag_ascii(TAG_MAKE, "Leica Camera AG"),
            tag_ascii(TAG_MODEL, "LEICA Q3"),
            tag_short(e, 274, &[1]),
            tag_short(e, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(e, TAG_ROWS_PER_STRIP, &[12]),
            tag_short(e, TAG_PLANAR_CONFIG, &[1]),
            TagValue { id: TAG_DNG_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            TagValue { id: TAG_DNG_BACKWARD_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "LEICA Q3"),
            tag_srational(e, 50721, &[
                (6722, 10000), (-635, 10000), (-963, 10000),
                (-4287, 10000), (12460, 10000), (2028, 10000),
                (-908, 10000), (2162, 10000), (5668, 10000),
            ]),
            tag_rational(e, 50728, &[(4720, 10000), (10000, 10000), (6310, 10000)]),
            tag_short(e, 50778, &[21]),
        ],
        sub_ifds: vec![sub],
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![vec![128u8; 16 * 12 * 3]],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    DngFile { endian: e, ifds: vec![ifd0] }.serialize().unwrap()
}

fn build_proraw_dng(w: usize, h: usize, bits: u16) -> Vec<u8> {
    let e = Endian { little: true };
    let samples = make_proraw_scene(w, h, bits);
    let tw = 256usize;
    let th = 256usize;
    let tx_cnt = w.div_ceil(tw);
    let ty_cnt = h.div_ceil(th);
    let mut tiles = Vec::with_capacity(tx_cnt * ty_cnt);
    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            let mut tile = vec![0u16; tw * th * 3];
            for r in 0..th {
                let sy = (ty * th + r).min(h - 1);
                for c in 0..tw {
                    let sx = (tx * tw + c).min(w - 1);
                    let s = (sy * w + sx) * 3;
                    let d = (r * tw + c) * 3;
                    tile[d..d + 3].copy_from_slice(&samples[s..s + 3]);
                }
            }
            tiles.push(packed::pack_integer_samples(&tile, tw, th, 3, bits, true).unwrap());
        }
    }
    let linear = RawIfd {
        tags: vec![
            tag_long(e, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(e, TAG_WIDTH, &[w as u32]),
            tag_long(e, TAG_HEIGHT, &[h as u32]),
            tag_short(e, TAG_BITS_PER_SAMPLE, &[bits, bits, bits]),
            tag_short(e, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(e, TAG_PHOTOMETRIC, &[PHOTO_LINEAR_RAW as u16]),
            tag_short(e, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_short(e, TAG_PLANAR_CONFIG, &[1]),
            tag_long(e, TAG_TILE_WIDTH, &[tw as u32]),
            tag_long(e, TAG_TILE_LENGTH, &[th as u32]),
            tag_short(e, 50714, &[0, 0, 0]),
            tag_long(e, 50717, &[(1 << bits) - 1, (1 << bits) - 1, (1 << bits) - 1]),
            tag_rational(e, 50719, &[(0, 1), (0, 1)]),
            tag_rational(e, 50720, &[(w as u32, 1), (h as u32, 1)]),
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
    let gm_w = w / 2;
    let gm_h = h / 2;
    let mut gm = Vec::with_capacity(gm_w * gm_h);
    for y in 0..gm_h {
        for x in 0..gm_w {
            gm.push(((x * 120 / gm_w + y * 100 / gm_h) as u8).min(255));
        }
    }
    let gainmap = RawIfd {
        tags: vec![
            tag_long(e, TAG_NEW_SUBFILE_TYPE, &[0x10001]),
            tag_long(e, TAG_WIDTH, &[gm_w as u32]),
            tag_long(e, TAG_HEIGHT, &[gm_h as u32]),
            tag_short(e, TAG_BITS_PER_SAMPLE, &[8]),
            tag_short(e, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(e, TAG_PHOTOMETRIC, &[PHOTO_BLACK_IS_ZERO as u16]),
            tag_short(e, TAG_SAMPLES_PER_PIXEL, &[1]),
            tag_long(e, TAG_ROWS_PER_STRIP, &[gm_h as u32]),
            tag_short(e, TAG_PLANAR_CONFIG, &[1]),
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
        tags: vec![TagValue {
            id: TAG_MAKER_NOTE,
            kind: TYPE_UNDEFINED,
            count: 20,
            data: b"Apple iOS\0\x00\x01MM\x00\x01\x00\x00\x00\x00".to_vec(),
        }],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: Vec::new(),
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    let ifd0 = RawIfd {
        tags: vec![
            tag_long(e, TAG_NEW_SUBFILE_TYPE, &[1]),
            tag_long(e, TAG_WIDTH, &[16]),
            tag_long(e, TAG_HEIGHT, &[12]),
            tag_short(e, TAG_BITS_PER_SAMPLE, &[8, 8, 8]),
            tag_short(e, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(e, TAG_PHOTOMETRIC, &[2]),
            tag_ascii(TAG_MAKE, "Apple"),
            tag_ascii(TAG_MODEL, "iPhone 16 Pro"),
            tag_short(e, 274, &[1]),
            tag_short(e, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(e, TAG_ROWS_PER_STRIP, &[12]),
            tag_short(e, TAG_PLANAR_CONFIG, &[1]),
            TagValue { id: TAG_DNG_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 6, 0, 0] },
            TagValue { id: TAG_DNG_BACKWARD_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "iPhone 16 Pro back triple camera"),
            tag_srational(e, 50721, &[
                (10000, 10000), (0, 10000), (0, 10000),
                (0, 10000), (10000, 10000), (0, 10000),
                (0, 10000), (0, 10000), (10000, 10000),
            ]),
            tag_rational(e, 50728, &[(1, 1), (1, 1), (1, 1)]),
            tag_short(e, 50778, &[21]),
        ],
        sub_ifds: vec![linear, gainmap],
        exif_ifd: Some(Box::new(exif)),
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![vec![64u8; 16 * 12 * 3]],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    DngFile { endian: e, ifds: vec![ifd0] }.serialize().unwrap()
}

fn build_float32_dng(w: usize, h: usize) -> Vec<u8> {
    let e = Endian { little: true };
    let mut bytes = Vec::with_capacity(w * h * 12);
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            bytes.extend_from_slice(&(0.1 + 1.5 * fx * (1.0 - fy * 0.5)).to_le_bytes());
            bytes.extend_from_slice(&(0.08 + 1.2 * (1.0 - fy)).to_le_bytes());
            bytes.extend_from_slice(&(0.05 + 0.9 * fy + 0.3 * fx).to_le_bytes());
        }
    }
    let ifd0 = RawIfd {
        tags: vec![
            tag_long(e, TAG_NEW_SUBFILE_TYPE, &[0]),
            tag_long(e, TAG_WIDTH, &[w as u32]),
            tag_long(e, TAG_HEIGHT, &[h as u32]),
            tag_short(e, TAG_BITS_PER_SAMPLE, &[32, 32, 32]),
            tag_short(e, TAG_COMPRESSION, &[COMP_NONE as u16]),
            tag_short(e, TAG_PHOTOMETRIC, &[PHOTO_LINEAR_RAW as u16]),
            tag_short(e, TAG_SAMPLES_PER_PIXEL, &[3]),
            tag_long(e, TAG_ROWS_PER_STRIP, &[h as u32]),
            tag_short(e, TAG_PLANAR_CONFIG, &[1]),
            tag_short(e, TAG_SAMPLE_FORMAT, &[3, 3, 3]),
            TagValue { id: TAG_DNG_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            TagValue { id: TAG_DNG_BACKWARD_VERSION, kind: TYPE_BYTE, count: 4, data: vec![1, 4, 0, 0] },
            tag_ascii(TAG_UNIQUE_CAMERA_MODEL, "HDR Merge DNG"),
            tag_srational(e, 50721, &[
                (10000, 10000), (0, 10000), (0, 10000),
                (0, 10000), (10000, 10000), (0, 10000),
                (0, 10000), (0, 10000), (10000, 10000),
            ]),
            tag_rational(e, 50728, &[(1, 1), (1, 1), (1, 1)]),
            tag_short(e, 50778, &[21]),
            tag_rational(e, 50719, &[(0, 1), (0, 1)]),
            tag_rational(e, 50720, &[(w as u32, 1), (h as u32, 1)]),
        ],
        sub_ifds: Vec::new(),
        exif_ifd: None,
        gps_ifd: None,
        interop_ifd: None,
        blocks: vec![bytes],
        jpeg_interchange: None,
        tiled: false,
        maker_note_offset: None,
    };
    DngFile { endian: e, ifds: vec![ifd0] }.serialize().unwrap()
}

fn oss_baselines(data: &[u8]) -> Vec<(&'static str, usize, f64)> {
    let mut res = Vec::new();

    let t = Instant::now();
    let z3 = zstd::bulk::compress(data, 3).unwrap();
    res.push(("OSS zstd -3", z3.len(), t.elapsed().as_secs_f64() * 1000.0));

    let t = Instant::now();
    let z9 = zstd::bulk::compress(data, 9).unwrap();
    res.push(("OSS zstd -9", z9.len(), t.elapsed().as_secs_f64() * 1000.0));

    let t = Instant::now();
    let mut fl = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    fl.write_all(data).unwrap();
    let fl_out = fl.finish().unwrap();
    res.push(("OSS flate2 -9", fl_out.len(), t.elapsed().as_secs_f64() * 1000.0));

    let t = Instant::now();
    let mut ld = libdeflater::Compressor::new(libdeflater::CompressionLvl::best());
    let mut ld_buf = vec![0u8; ld.zlib_compress_bound(data.len())];
    let ld_len = ld.zlib_compress(data, &mut ld_buf).unwrap();
    res.push(("OSS libdeflate -12", ld_len, t.elapsed().as_secs_f64() * 1000.0));

    let t = Instant::now();
    let mut br_out = Vec::new();
    {
        let mut w = brotli::CompressorWriter::new(&mut br_out, 4096, 6, 22);
        w.write_all(data).unwrap();
    }
    res.push(("OSS brotli -q6", br_out.len(), t.elapsed().as_secs_f64() * 1000.0));

    res
}

fn main() {
    let dir = PathBuf::from("/tmp/tinydng_verify");
    let _ = fs::create_dir_all(&dir);

    println!("=== 1. DNG / Apple ProRAW Lossless Compression Benchmarks ===\n");
    let dng_cases: Vec<(&str, Vec<u8>)> = vec![
        ("bayer_14bit_1024x768", build_bayer_dng(1024, 768, 14)),
        ("bayer_16bit_1024x768", build_bayer_dng(1024, 768, 16)),
        ("proraw_12bit_1024x768", build_proraw_dng(1024, 768, 12)),
        ("hdr_float32_512x384", build_float32_dng(512, 384)),
    ];

    for (name, orig) in &dng_cases {
        fs::write(dir.join(format!("{name}_orig.dng")), orig).unwrap();
        println!("--- {name} (original: {} bytes) ---", orig.len());

        let t = Instant::now();
        let compat = recompress_dng(orig, DngOptions { mode: DngCompressionMode::Compatible, allow_retile: true })
            .unwrap()
            .unwrap();
        let compat_ms = t.elapsed().as_secs_f64() * 1000.0;
        assert!(verify_dng_samples(orig, &compat.bytes).unwrap());
        fs::write(dir.join(format!("{name}_sof3.dng")), &compat.bytes).unwrap();
        println!(
            "  tinydng Compatible ({:<12}): {:>9} bytes ({:>5.1}% saved)  {:>6.1} ms  [valid .dng]",
            compat.codec.as_str(),
            compat.bytes.len(),
            (1.0 - compat.bytes.len() as f64 / orig.len() as f64) * 100.0,
            compat_ms
        );

        let t = Instant::now();
        let modern = recompress_dng(orig, DngOptions { mode: DngCompressionMode::ModernJxl, allow_retile: true })
            .unwrap()
            .unwrap();
        let modern_ms = t.elapsed().as_secs_f64() * 1000.0;
        assert!(verify_dng_samples(orig, &modern.bytes).unwrap());
        fs::write(dir.join(format!("{name}_jxl.dng")), &modern.bytes).unwrap();
        println!(
            "  tinydng ModernJxl  ({:<12}): {:>9} bytes ({:>5.1}% saved)  {:>6.1} ms  [valid DNG 1.7]",
            modern.codec.as_str(),
            modern.bytes.len(),
            (1.0 - modern.bytes.len() as f64 / orig.len() as f64) * 100.0,
            modern_ms
        );

        for (label, sz, ms) in oss_baselines(orig) {
            println!(
                "  {:<33}: {:>9} bytes ({:>5.1}% saved)  {:>6.1} ms  [non-DNG blob]",
                label,
                sz,
                (1.0 - sz as f64 / orig.len() as f64) * 100.0,
                ms
            );
        }
        println!();
    }
}
