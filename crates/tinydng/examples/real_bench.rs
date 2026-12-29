//! Real-world camera DNG / Apple ProRAW benchmark & comparator against open-source codecs.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tinydng::{
    inspect_dng, is_dng, recompress_dng, verify_dng_samples, DngCompressionMode, DngOptions,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let in_dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("/tmp/real_raws"));
    let out_dir = PathBuf::from(args.get(2).map(String::as_str).unwrap_or("/tmp/real_raws_out"));
    fs::create_dir_all(&out_dir).unwrap();

    let mut files: Vec<PathBuf> = fs::read_dir(&in_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    for path in files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let data = fs::read(&path).unwrap();
        let orig_len = data.len();
        println!("============================================================");
        println!("FILE: {} ({:.2} MB / {} bytes)", name, orig_len as f64 / 1_048_576.0, orig_len);

        // Open-source generic baselines on the exact file
        let t_z3 = Instant::now();
        let z3 = zstd::bulk::compress(&data, 3).unwrap();
        let z3_ms = t_z3.elapsed().as_secs_f64() * 1000.0;

        let t_z9 = Instant::now();
        let z9 = zstd::bulk::compress(&data, 9).unwrap();
        let z9_ms = t_z9.elapsed().as_secs_f64() * 1000.0;

        let t_ld = Instant::now();
        let mut ld = libdeflater::Compressor::new(libdeflater::CompressionLvl::new(6).unwrap());
        let mut ld_buf = vec![0u8; ld.zlib_compress_bound(data.len())];
        let ld_len = ld.zlib_compress(&data, &mut ld_buf).unwrap();
        let ld_ms = t_ld.elapsed().as_secs_f64() * 1000.0;

        if ext == "dng" || is_dng(&data) {
            match inspect_dng(&data) {
                Ok(info) => println!(
                    "  DNG Info: {}x{} {}ch {}-bit photo={} comp={} ver={:?} proraw={} subIFDs={} model={:?}",
                    info.width,
                    info.height,
                    info.samples_per_pixel,
                    info.bits_per_sample,
                    info.photometric,
                    info.compression,
                    info.dng_version,
                    info.is_apple_proraw,
                    info.sub_ifd_count,
                    info.model
                ),
                Err(e) => println!("  DNG Inspect Error: {e}"),
            }

            // 1. Compatible DNG 1.4 (SOF3 / Deflate)
            let t = Instant::now();
            match recompress_dng(
                &data,
                DngOptions {
                    mode: DngCompressionMode::Compatible,
                    allow_retile: true,
                },
            ) {
                Ok(Some(out)) => {
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    let ok = verify_dng_samples(&data, &out.bytes).unwrap_or(false);
                    let pct = (1.0 - out.bytes.len() as f64 / orig_len as f64) * 100.0;
                    println!(
                        "  tinydng Compatible ({:<12}): {:>10} B ({:>+5.1}% saved) {:>7.1} ms  verified={} ifds={}",
                        out.codec.as_str(),
                        out.bytes.len(),
                        pct,
                        ms,
                        ok,
                        out.ifds_recompressed
                    );
                    let out_path = out_dir.join(format!("{}_sof3.dng", stem(&path)));
                    fs::write(&out_path, &out.bytes).unwrap();
                }
                Ok(None) => println!("  tinydng Compatible: already optimal (no smaller output) ({:.1} ms)", t.elapsed().as_secs_f64() * 1000.0),
                Err(e) => println!("  tinydng Compatible: declined/error: {e}"),
            }

            // 2. Modern DNG 1.7 (JXL 52546)
            let t = Instant::now();
            match recompress_dng(
                &data,
                DngOptions {
                    mode: DngCompressionMode::ModernJxl,
                    allow_retile: true,
                },
            ) {
                Ok(Some(out)) => {
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    let ok = verify_dng_samples(&data, &out.bytes).unwrap_or(false);
                    let pct = (1.0 - out.bytes.len() as f64 / orig_len as f64) * 100.0;
                    println!(
                        "  tinydng ModernJxl  ({:<12}): {:>10} B ({:>+5.1}% saved) {:>7.1} ms  verified={} ifds={}",
                        out.codec.as_str(),
                        out.bytes.len(),
                        pct,
                        ms,
                        ok,
                        out.ifds_recompressed
                    );
                    let out_path = out_dir.join(format!("{}_jxl.dng", stem(&path)));
                    fs::write(&out_path, &out.bytes).unwrap();
                }
                Ok(None) => println!("  tinydng ModernJxl : already optimal ({:.1} ms)", t.elapsed().as_secs_f64() * 1000.0),
                Err(e) => println!("  tinydng ModernJxl : declined/error: {e}"),
            }
        } else {
            println!("  Skipping non-DNG file (.{ext})");
        }

        println!(
            "  OSS zstd -3                      : {:>10} B ({:>+5.1}% saved) {:>7.1} ms",
            z3.len(),
            (1.0 - z3.len() as f64 / orig_len as f64) * 100.0,
            z3_ms
        );
        println!(
            "  OSS zstd -9                      : {:>10} B ({:>+5.1}% saved) {:>7.1} ms",
            z9.len(),
            (1.0 - z9.len() as f64 / orig_len as f64) * 100.0,
            z9_ms
        );
        println!(
            "  OSS libdeflate -6                : {:>10} B ({:>+5.1}% saved) {:>7.1} ms",
            ld_len,
            (1.0 - ld_len as f64 / orig_len as f64) * 100.0,
            ld_ms
        );
    }
}

fn stem(p: &Path) -> String {
    p.file_stem().unwrap().to_string_lossy().to_string()
}
