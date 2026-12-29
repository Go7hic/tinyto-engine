use std::{env, fs, path::PathBuf, process::ExitCode, time::Instant};
use tinyto::{convert_lossless, encode_rgba, optimize_lossless, Effort, Format};

fn usage() -> &'static str {
    "Usage:\n  bench_codec optimize <format> <fast|smart|archive> <in> <out>\n  bench_codec convert <png|webp|jxl|avif> <in.png> <out>\n  bench_codec encode <png|webp|jxl|avif|heic> <quality:0..100> <in.png> <out>"
}

fn parse_effort(s: &str) -> Result<Effort, String> {
    match s {
        "fast" => Ok(Effort::Fast),
        "smart" => Ok(Effort::Smart),
        "archive" => Ok(Effort::Archive),
        _ => Err(format!("unknown effort: {s}")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return Err(usage().to_string());
    }
    match args[0].as_str() {
        "optimize" => {
            if args.len() != 5 {
                return Err(usage().to_string());
            }
            let fmt = Format::from_name(&args[1]).ok_or_else(|| format!("unknown format: {}", args[1]))?;
            let effort = parse_effort(&args[2])?;
            let input_path = PathBuf::from(&args[3]);
            let output_path = PathBuf::from(&args[4]);
            let input = fs::read(&input_path).map_err(|e| format!("read {}: {e}", input_path.display()))?;
            let t0 = Instant::now();
            let result = optimize_lossless(&input, Some(fmt), effort).map_err(|e| e.to_string())?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (out_bytes, changed) = match result {
                Some(b) => (b, true),
                None => (input.clone(), false),
            };
            fs::write(&output_path, &out_bytes)
                .map_err(|e| format!("write {}: {e}", output_path.display()))?;
            println!(
                "{{\"mode\":\"optimize\",\"format\":\"{}\",\"effort\":\"{}\",\"input_bytes\":{},\"output_bytes\":{},\"changed\":{},\"wall_ms\":{:.3}}}",
                fmt.as_str(),
                args[2],
                input.len(),
                out_bytes.len(),
                changed,
                elapsed_ms
            );
            Ok(())
        }
        "convert" => {
            if args.len() != 4 {
                return Err(usage().to_string());
            }
            let fmt = Format::from_name(&args[1]).ok_or_else(|| format!("unknown format: {}", args[1]))?;
            let input_path = PathBuf::from(&args[2]);
            let output_path = PathBuf::from(&args[3]);
            let input = fs::read(&input_path).map_err(|e| format!("read {}: {e}", input_path.display()))?;
            let t0 = Instant::now();
            let out_bytes = convert_lossless(&input, fmt).map_err(|e| e.to_string())?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&output_path, &out_bytes)
                .map_err(|e| format!("write {}: {e}", output_path.display()))?;
            println!(
                "{{\"mode\":\"convert\",\"format\":\"{}\",\"input_bytes\":{},\"output_bytes\":{},\"wall_ms\":{:.3}}}",
                fmt.as_str(),
                input.len(),
                out_bytes.len(),
                elapsed_ms
            );
            Ok(())
        }
        "encode" => {
            if args.len() != 5 {
                return Err(usage().to_string());
            }
            let fmt = Format::from_name(&args[1]).ok_or_else(|| format!("unknown format: {}", args[1]))?;
            let quality: u8 = args[2].parse().map_err(|_| format!("invalid quality: {}", args[2]))?;
            let input_path = PathBuf::from(&args[3]);
            let output_path = PathBuf::from(&args[4]);
            let input = fs::read(&input_path).map_err(|e| format!("read {}: {e}", input_path.display()))?;
            let limits = tinyto::png::ReadLimits {
                max_decoded_bytes: 64 << 20,
                max_pixels: 16 << 20,
            };
            let png = tinyto::png::Png::read(&input, limits).map_err(|e| format!("{e:?}"))?;
            let (w, h) = png.dimensions();
            let rgba = png.rgba8().into_flattened();
            let t0 = Instant::now();
            let out_bytes = encode_rgba(&rgba, w, h, fmt, quality).map_err(|e| e.to_string())?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            fs::write(&output_path, &out_bytes)
                .map_err(|e| format!("write {}: {e}", output_path.display()))?;
            println!(
                "{{\"mode\":\"encode\",\"format\":\"{}\",\"quality\":{},\"width\":{},\"height\":{},\"input_bytes\":{},\"output_bytes\":{},\"wall_ms\":{:.3}}}",
                fmt.as_str(),
                quality,
                w,
                h,
                input.len(),
                out_bytes.len(),
                elapsed_ms
            );
            Ok(())
        }
        _ => Err(usage().to_string()),
    }
}
