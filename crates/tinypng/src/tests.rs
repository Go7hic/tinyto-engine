use super::*;
use libdeflater::{CompressionLvl, Compressor, Decompressor};
use png::{
    AdaptiveFilterType, BitDepth, ColorType, Compression, Decoder, Encoder, Transformations,
};
use std::fs::{self, File};
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;
use std::time::Instant;

#[test]
fn preserves_grayscale_samples() {
    let gray = [0, 8, 21, 37, 42, 248, 128, 96, 64, 32, 16, 255];
    let expected: Vec<_> = gray.iter().map(|&v| [v, v, v, 255]).collect();
    assert_roundtrip(4, 3, Pixels::Gray8(&gray), &expected);
}

#[test]
fn preserves_rgb_samples() {
    let rgb = [
        0, 1, 2, 23, 192, 143, 255, 13, 32, 1, 2, 0, 14, 22, 80, 5, 5, 5,
    ];
    let expected: Vec<_> = rgb
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2], 255])
        .collect();
    assert_roundtrip(3, 2, Pixels::Rgb8(&rgb), &expected);
}

#[test]
fn preserves_straight_alpha_and_hidden_rgb() {
    let expected = [
        [13, 227, 52, 0],
        [121, 232, 54, 1],
        [251, 3, 87, 128],
        [43, 32, 156, 255],
        [3, 4, 229, 0],
        [252, 253, 254, 254],
    ];
    assert_roundtrip(3, 2, Pixels::Rgba8(expected.as_flattened()), &expected);
}

#[test]
fn packs_indexed_rows_and_preserves_palette_alpha() {
    for (count, depth) in [
        (1, BitDepth::One),
        (2, BitDepth::One),
        (3, BitDepth::Two),
        (4, BitDepth::Two),
        (5, BitDepth::Four),
        (16, BitDepth::Four),
        (17, BitDepth::Eight),
        (256, BitDepth::Eight),
    ] {
        let palette: Vec<_> = (0..count)
            .map(|i| {
                let i = i as u8;
                [255 - i, i, i.wrapping_mul(113), i]
            })
            .collect();
        let indices: Vec<_> = (0..21).map(|i| ((count - 1 + i) % count) as u8).collect();
        let expected: Vec<_> = indices.iter().map(|&i| palette[usize::from(i)]).collect();
        let encoded = assert_roundtrip(
            7,
            3,
            Pixels::Indexed {
                indices: &indices,
                palette: &palette,
            },
            &expected,
        );
        let document = Png::read(&encoded, ReadLimits::default()).unwrap();
        let indexed = document.indexed().unwrap();
        assert_eq!(indexed.palette, palette);
        assert_eq!(indexed.indices, indices);
        let reader = Decoder::new(Cursor::new(encoded)).read_info().unwrap();
        assert_eq!(reader.info().color_type, ColorType::Indexed);
        assert_eq!(reader.info().bit_depth, depth, "palette size {count}");
    }
}

#[test]
fn rejects_invalid_rasters() {
    for (width, height, pixels) in [
        (0, 1, Pixels::Gray8(&[])),
        (1, 0, Pixels::Gray8(&[])),
        (1 << 31, 1, Pixels::Gray8(&[])),
        (1, 1 << 31, Pixels::Gray8(&[])),
        (i32::MAX as u32, i32::MAX as u32, Pixels::Rgba8(&[])),
        (2, 2, Pixels::Gray8(&[0; 3])),
        (1, 1, Pixels::Rgb8(&[0; 4])),
        (2, 1, Pixels::Rgba8(&[0; 7])),
        (
            2,
            1,
            Pixels::Indexed {
                indices: &[0],
                palette: &[[0; 4]],
            },
        ),
        (
            1,
            1,
            Pixels::Indexed {
                indices: &[0],
                palette: &[],
            },
        ),
        (
            1,
            1,
            Pixels::Indexed {
                indices: &[0],
                palette: &[[0; 4]; 257],
            },
        ),
        (
            1,
            1,
            Pixels::Indexed {
                indices: &[1],
                palette: &[[0; 4]],
            },
        ),
    ] {
        assert!(encode_png(Raster {
            width,
            height,
            pixels
        })
        .is_err());
    }
}

fn assert_roundtrip(width: u32, height: u32, pixels: Pixels<'_>, expected: &[[u8; 4]]) -> Vec<u8> {
    let encoded = encode_png(Raster {
        width,
        height,
        pixels,
    })
    .unwrap();
    let (dimensions, decoded) = decode_rgba8(&encoded);
    assert_eq!(dimensions, (width, height));
    assert_eq!(decoded, expected);
    encoded
}

fn decode_rgba8(png: &[u8]) -> ((u32, u32), Vec<[u8; 4]>) {
    let mut decoder = Decoder::new(Cursor::new(png));
    decoder.set_transformations(Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let mut samples = vec![0; reader.output_buffer_size()];
    let frame = reader.next_frame(&mut samples).unwrap();
    reader.finish().unwrap();
    assert_eq!(frame.bit_depth, BitDepth::Eight);
    let rgba = samples[..frame.buffer_size()]
        .chunks_exact(frame.color_type.samples())
        .map(|p| match frame.color_type {
            ColorType::Grayscale => [p[0], p[0], p[0], 255],
            ColorType::GrayscaleAlpha => [p[0], p[0], p[0], p[1]],
            ColorType::Rgb => [p[0], p[1], p[2], 255],
            ColorType::Rgba => [p[0], p[1], p[2], p[3]],
            ColorType::Indexed => unreachable!("EXPAND expands indexed pixels"),
        })
        .collect();
    ((frame.width, frame.height), rgba)
}

#[test]
#[ignore = "requires a PNG fixture manifest and output TSV path"]
fn compare_fixed_png_streams() {
    let manifest = std::env::var_os("TINYTO_PNG_BENCH_INPUTS").expect("TINYTO_PNG_BENCH_INPUTS");
    let out = std::env::var_os("TINYTO_PNG_BENCH_OUT").expect("TINYTO_PNG_BENCH_OUT");
    let inputs = fs::read_to_string(manifest).expect("read PNG fixture manifest");
    let mut raster_output = std::env::var_os("TINYTO_PNG_RASTER_BENCH_OUT").map(|raster_out| {
        assert_ne!(out, raster_out, "use separate TSV paths for the benchmarks");
        let mut output = BufWriter::new(File::create(raster_out).expect("create raster benchmark TSV"));
        writeln!(
            output,
            "group\tpath\trepeat\twidth\theight\trgba_bytes\tnative_png_bytes\tnative_wall_ms\tpng_fast_bytes\tpng_fast_wall_ms\tpng_best_bytes\tpng_best_wall_ms"
        )
        .unwrap();
        output
    });
    let mut output = BufWriter::new(File::create(out).expect("create PNG benchmark TSV"));
    writeln!(
        output,
        "group\tpath\trepeat\traw_bytes\toriginal_idat_bytes\tnative_bytes\tnative_wall_ms\tlibdeflate6_bytes\tlibdeflate6_wall_ms\tlibdeflate12_bytes\tlibdeflate12_wall_ms\tpng_roundtrip\tnative_fixed_blocks_bytes\tnative_fixed_blocks_wall_ms"
    )
    .unwrap();

    let cases = inputs.lines().filter(|line| !line.is_empty());
    assert!(cases.clone().next().is_some(), "empty PNG fixture manifest");
    for (case_index, line) in cases.enumerate() {
        let (group, path) = line.split_once('\t').expect("group<TAB>absolute PNG path");
        assert!(!group.is_empty() && !path.contains('\t') && Path::new(path).is_absolute());
        let png = fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        let reader = Decoder::new(Cursor::new(&png)).read_info().unwrap();
        let info = reader.info();
        assert!(!info.interlaced, "{path}: interlaced PNG is unsupported");
        assert!(
            info.animation_control.is_none(),
            "{path}: animated PNG is unsupported"
        );
        let row_bits = usize::try_from(info.width)
            .unwrap()
            .checked_mul(info.color_type.samples() * info.bit_depth as usize)
            .unwrap();
        let raw_len = (row_bits.div_ceil(8) + 1)
            .checked_mul(info.height as usize)
            .unwrap();
        let idat = collect_idat(&png, path);
        let mut decoder = Decompressor::new();
        let mut raw = vec![0; raw_len];
        assert_eq!(
            decoder
                .zlib_decompress(&idat, &mut raw)
                .unwrap_or_else(|error| panic!("{path}: {error:?}")),
            raw_len,
            "{path}: unexpected inflated scanline size"
        );

        let roundtrip = if info.bit_depth == BitDepth::Sixteen {
            "skipped-16-bit"
        } else {
            let (dimensions, samples) = decode_rgba8(&png);
            if let Some(output) = &mut raster_output {
                compare_raster_encoders(group, path, case_index, dimensions, &samples, output);
            } else {
                let encoded = encode_raster(dimensions, samples.as_flattened(), None);
                verify_rgba8(&encoded, dimensions, &samples, path, "native");
            }
            "verified"
        };

        let mut verification = vec![0; raw_len];
        let algorithms = [None, Some(6), Some(12), None];
        for repeat in 0..3 {
            let mut measurements = [(0, 0.0); 4];
            for offset in 0..algorithms.len() {
                let index = (case_index + repeat + offset) % algorithms.len();
                let start = Instant::now();
                let compressed = match (index, algorithms[index]) {
                    (0, _) => deflate::compress(&raw),
                    (3, _) => deflate::compress_fixed_blocks(&raw),
                    (_, Some(level)) => libdeflate_zlib(&raw, level),
                    _ => unreachable!(),
                };
                measurements[index] = (compressed.len(), start.elapsed().as_secs_f64() * 1000.0);

                let written = decoder
                    .zlib_decompress(&compressed, &mut verification)
                    .unwrap_or_else(|error| panic!("{path}: compressor {index}: {error:?}"));
                assert_eq!(written, raw_len, "{path}: compressor {index}");
                assert!(
                    verification == raw,
                    "{path}: compressor {index} changed scanlines"
                );
            }
            let [(native_bytes, native_ms), (lib6_bytes, lib6_ms), (lib12_bytes, lib12_ms), (fixed_bytes, fixed_ms)] =
                measurements;
            assert!(
                native_bytes <= fixed_bytes,
                "{path}: adaptive block regression"
            );
            let repeat = repeat + 1;
            writeln!(
                output,
                "{group}\t{path}\t{repeat}\t{raw_len}\t{}\t{native_bytes}\t{native_ms:.6}\t{lib6_bytes}\t{lib6_ms:.6}\t{lib12_bytes}\t{lib12_ms:.6}\t{roundtrip}\t{fixed_bytes}\t{fixed_ms:.6}",
                idat.len()
            )
            .unwrap();
        }
    }
    output.flush().unwrap();
    if let Some(output) = &mut raster_output {
        output.flush().unwrap();
    }
}

fn compare_raster_encoders(
    group: &str,
    path: &str,
    case_index: usize,
    dimensions: (u32, u32),
    samples: &[[u8; 4]],
    output: &mut impl Write,
) {
    let algorithms = [
        ("native", None),
        ("png Fast", Some(Compression::Fast)),
        ("png Best", Some(Compression::Best)),
    ];
    let rgba = samples.as_flattened();
    let (width, height) = dimensions;
    let rgba_bytes = rgba.len();
    for repeat in 0..3 {
        let mut measurements = [(0, 0.0); 3];
        for offset in 0..algorithms.len() {
            let index = (case_index + repeat + offset) % algorithms.len();
            let (name, compression) = algorithms[index];
            let start = Instant::now();
            let encoded = encode_raster(dimensions, rgba, compression);
            measurements[index] = (encoded.len(), start.elapsed().as_secs_f64() * 1000.0);
            verify_rgba8(&encoded, dimensions, samples, path, name);
        }
        let [(native_bytes, native_ms), (fast_bytes, fast_ms), (best_bytes, best_ms)] =
            measurements;
        let repeat = repeat + 1;
        writeln!(
            output,
            "{group}\t{path}\t{repeat}\t{width}\t{height}\t{rgba_bytes}\t{native_bytes}\t{native_ms:.6}\t{fast_bytes}\t{fast_ms:.6}\t{best_bytes}\t{best_ms:.6}",
        )
        .unwrap();
    }
}

fn encode_raster(
    (width, height): (u32, u32),
    rgba: &[u8],
    compression: Option<Compression>,
) -> Vec<u8> {
    let Some(compression) = compression else {
        return encode_png(Raster {
            width,
            height,
            pixels: Pixels::Rgba8(rgba),
        })
        .unwrap();
    };
    let mut encoded = Vec::new();
    let mut encoder = Encoder::new(&mut encoded, width, height);
    encoder.set_color(ColorType::Rgba);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_compression(compression);
    // Fast and Best both request adaptive filtering. Fast can internally fall
    // back to unfiltered stored blocks when they would be smaller.
    encoder.set_adaptive_filter(AdaptiveFilterType::Adaptive);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(rgba).unwrap();
    writer.finish().unwrap();
    encoded
}

fn verify_rgba8(
    encoded: &[u8],
    dimensions: (u32, u32),
    samples: &[[u8; 4]],
    path: &str,
    encoder: &str,
) {
    let (decoded_dimensions, decoded) = decode_rgba8(encoded);
    assert_eq!(decoded_dimensions, dimensions, "{path}: {encoder}");
    assert!(decoded == samples, "{path}: {encoder} changed PNG samples");
}

fn collect_idat(png: &[u8], path: &str) -> Vec<u8> {
    let mut chunks = &png[8..];
    let mut idat = Vec::new();
    while chunks.len() >= 12 {
        let len = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
        assert!(len <= chunks.len() - 12, "{path}: truncated PNG chunk");
        let name = &chunks[4..8];
        if name == b"IDAT" {
            idat.extend_from_slice(&chunks[8..8 + len]);
        }
        chunks = &chunks[12 + len..];
        if name == b"IEND" {
            assert!(!idat.is_empty(), "{path}: missing IDAT");
            return idat;
        }
    }
    panic!("{path}: missing IEND");
}

fn libdeflate_zlib(raw: &[u8], level: i32) -> Vec<u8> {
    let mut encoder = Compressor::new(CompressionLvl::new(level).unwrap());
    let mut out = vec![0; encoder.zlib_compress_bound(raw.len())];
    let written = encoder.zlib_compress(raw, &mut out).unwrap();
    out.truncate(written);
    out
}

#[test]
fn chunk_crc_matches_reference_across_lengths() {
    fn ref_crc(name: &[u8; 4], data: &[u8]) -> u32 {
        let mut crc = u32::MAX;
        for &byte in name.iter().chain(data) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 == 0 {
                    crc >> 1
                } else {
                    (crc >> 1) ^ 0xedb8_8320
                };
            }
        }
        !crc
    }
    let mut state = 0x55aa_1234u32;
    for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 257, 4099] {
        let data: Vec<u8> = (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let expected = ref_crc(b"IDAT", &data);
        assert_eq!(chunk_crc_slice8(b"IDAT", &data), expected, "slice8 len={len}");
        assert_eq!(chunk_crc(b"IDAT", &data), expected, "crc len={len}");
    }
}

#[test]
fn archive_deflate_roundtrips_all_efforts() {
    let mut input = Vec::with_capacity(260_000);
    // Mix structured repeats, text-like patterns, and noise across multiple groups.
    for i in 0..260_000usize {
        if i % 4096 < 1024 {
            input.push((i % 17) as u8);
        } else if i % 4096 < 2500 {
            input.push(b"the quick brown fox jumps over the lazy dog "[i % 44]);
        } else {
            let x = (i as u32).wrapping_mul(0x9e37_79b1);
            input.push(((x >> 16) ^ (x >> 8)) as u8);
        }
    }
    let mut decompressor = Decompressor::new();
    let mut decoded = vec![0u8; input.len()];
    for effort in [
        DeflateEffort::Fast,
        DeflateEffort::Smart,
        DeflateEffort::Archive,
        DeflateEffort::ZipFast,
        DeflateEffort::ZipArchive,
    ] {
        let compressed = deflate::archive::compress_entry(&input, effort, true);
        let written = decompressor
            .deflate_decompress(&compressed, &mut decoded)
            .unwrap();
        assert_eq!(written, input.len());
        assert_eq!(decoded, input);
    }
}
