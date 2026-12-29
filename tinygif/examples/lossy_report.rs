//! The lossy layer measured with the built-in judge.
//!
//! `cargo run --release -p tinygif --features judge,parallel --example lossy_report -- run 68,72,75,82,88 a.gif dir/`
//!   encodes each file at each target and prints bytes, judged mean and worst, encodes, judge
//!   calls and wall time, with the Exact size for reference.
//!
//! `... -- sweep 48,64,80,96 a.gif`
//!   encodes each file at fixed λ indices and prints bytes and the judge's scores (the curves the
//!   search's prior is read from). Encoding and judging have separate wall and all-thread CPU
//!   times in milliseconds. CPU times are zero on platforms without `cpu_seconds` support.
//!
//! `TINYGIF_EFFORT=fast|normal|max` picks the effort (default normal).
//! `TINYGIF_OUT_DIR=/existing/directory` saves successful run/sweep outputs for inspection.
//! `TINYGIF_TRACE=1` prints each RD search probe's bytes, verdict and elapsed time to stderr.
//! `TINYGIF_TRACE_SAMPLES=1 ... -- judge 75 source.gif output.gif` prints each sampled
//! source-frame score of one existing output, without re-encoding it.
//! `... -- mix 75 source.gif base.gif repair.gif 6 output.gif` replaces the named (one-based)
//! displayed base frames with repair frames and Exact-encodes the result. This isolates which
//! frames a compact candidate must repair before changing the production search.
//! `... -- frame-error source.gif candidate.gif` prints per-frame RGB squared error and changed
//! pixel counts, a cheap way to rank repair candidates before running the full judge.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tinygif::tooling::Session;
use tinygif::{
    Animation, DecodeLimits, Effort, Error, Fidelity, Judge, ModeUsed, Options, Ssimulacra2Judge,
    Verdict,
};

fn effort() -> Effort {
    match std::env::var("TINYGIF_EFFORT").as_deref() {
        Ok("fast") => Effort::Fast,
        Ok("max") => Effort::Max,
        _ => Effort::Normal,
    }
}

fn files(args: &[String]) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for arg in args {
        let path = Path::new(arg);
        if path.is_dir() {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(path)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "gif"))
                .collect();
            inside.sort();
            paths.extend(inside);
        } else {
            paths.push(path.to_path_buf());
        }
    }
    paths
}

#[cfg(target_os = "macos")]
extern "C" {
    fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
}

/// CPU seconds this process has used so far (all threads; the wall clock of a busy machine is
/// not the cost of the work). Zero where `getrusage` is not wired up.
fn cpu_seconds() -> f64 {
    #[cfg(target_os = "macos")]
    {
        let mut r = [0i64; 18];
        // SAFETY: `getrusage` fills a struct rusage, which is smaller than 18 words.
        unsafe { getrusage(0, &mut r) };
        let micros = |sec: i64, usec: i64| sec as f64 + (usec & 0xffff_ffff) as f64 * 1e-6;
        micros(r[0], r[1]) + micros(r[2], r[3])
    }
    #[cfg(not(target_os = "macos"))]
    {
        0.0
    }
}

/// `memory_estimate` for a judged encode of `source`, in MiB.
fn estimate_mib(source: &Animation, input_bytes: usize) -> f64 {
    let (width, height) = source.canvas();
    let shape = tinygif::Shape {
        width,
        height,
        frames: source.frame_count() as u32,
        input_bytes: input_bytes as u64,
    };
    let options = Options::new(Fidelity::perceptual(75.0));
    tinygif::memory_estimate(&shape, &options) as f64 / (1 << 20) as f64
}

fn name(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("run");
    if mode == "frame-error" {
        frame_error(&args);
        return;
    }
    if mode == "mix" {
        mix(&args);
        return;
    }
    if mode == "judge" || mode == "judge-all" {
        assert_eq!(args.len(), 4, "judge needs target, source GIF, output GIF");
        let source = Animation::decode(&std::fs::read(&args[2]).unwrap(), DecodeLimits::default())
            .expect("source decodes");
        let bytes = std::fs::read(&args[3]).unwrap();
        let target: f64 = args[1].parse().unwrap();
        if mode == "judge-all" && (source.canvas().0 < 8 || source.canvas().1 < 8) {
            let output =
                Animation::decode(&bytes, DecodeLimits::default()).expect("candidate decodes");
            if !same_timeline(&source, &output) {
                eprintln!("small canvas must be exact");
                std::process::exit(2);
            }
            println!("exact small-canvas timeline");
            return;
        }
        let judge = Ssimulacra2Judge::new(&source, target).expect("judge");
        let verdict = judge.assess(&bytes).expect("assess");
        println!("{verdict:?}");
        if mode == "judge-all" {
            if !verdict.passes() {
                std::process::exit(2);
            }
            let Some(below) = judge
                .frames_below(&bytes, target - 10.0, None)
                .expect("feedback")
            else {
                eprintln!("candidate has no complete frame feedback");
                std::process::exit(2);
            };
            println!("below-threshold frames: {below:?}");
            if !verdict.passes() || !below.is_empty() {
                std::process::exit(2);
            }
        }
        return;
    }
    let list: Vec<f64> = args
        .get(1)
        .map(|s| s.split(',').map(|v| v.parse().unwrap()).collect())
        .unwrap_or_default();
    let paths = files(&args[2.min(args.len())..]);
    match mode {
        "sweep" => sweep(&list, &paths),
        _ => run(&list, &paths),
    }
}

fn same_timeline(a: &Animation, b: &Animation) -> bool {
    if a.canvas() != b.canvas() || a.repeat() != b.repeat() {
        return false;
    }
    let (mut i, mut j, mut ra, mut rb) = (0usize, 0usize, 0u32, 0u32);
    while i < a.frame_count() && j < b.frame_count() {
        let (pa, da) = a.frame(i).unwrap();
        let (pb, db) = b.frame(j).unwrap();
        if pa != pb {
            return false;
        }
        if ra == 0 {
            ra = u32::from(da.centiseconds());
        }
        if rb == 0 {
            rb = u32::from(db.centiseconds());
        }
        let dt = ra.min(rb);
        ra -= dt;
        rb -= dt;
        if ra == 0 {
            i += 1;
        }
        if rb == 0 {
            j += 1;
        }
    }
    i == a.frame_count() && j == b.frame_count()
}

fn frame_error(args: &[String]) {
    assert_eq!(args.len(), 3, "frame-error needs source and candidate GIFs");
    let source = Animation::decode(&std::fs::read(&args[1]).unwrap(), DecodeLimits::default())
        .expect("source decodes");
    let candidate = Animation::decode(&std::fs::read(&args[2]).unwrap(), DecodeLimits::default())
        .expect("candidate decodes");
    assert_eq!(source.canvas(), candidate.canvas(), "canvas differs");
    assert_eq!(
        source.frame_count(),
        candidate.frame_count(),
        "frame count differs"
    );
    println!("frame\tchanged\trgb_sse\trgb_mse");
    for frame in 0..source.frame_count() {
        let (original, delay) = source.frame(frame).expect("frame in range");
        let (shown, shown_delay) = candidate.frame(frame).expect("frame in range");
        assert_eq!(delay, shown_delay, "frame {} delay differs", frame + 1);
        let mut changed = 0u64;
        let mut sse = 0u64;
        for (&a, &b) in original.iter().zip(shown) {
            changed += u64::from(a != b);
            if a.is_transparent() || b.is_transparent() {
                assert_eq!(a.is_transparent(), b.is_transparent(), "alpha differs");
            }
            for (x, y) in a.to_rgb().into_iter().zip(b.to_rgb()) {
                sse += (i32::from(x) - i32::from(y)).unsigned_abs().pow(2) as u64;
            }
        }
        let mse = sse as f64 / (original.len() * 3) as f64;
        println!("{}\t{changed}\t{sse}\t{mse:.4}", frame + 1);
    }
}

fn mix(args: &[String]) {
    assert_eq!(
        args.len(),
        7,
        "mix needs target, source, base, repair, frame list, output"
    );
    let target: f64 = args[1].parse().expect("numeric target");
    let source = Animation::decode(&std::fs::read(&args[2]).unwrap(), DecodeLimits::default())
        .expect("source decodes");
    let candidate = Animation::decode(&std::fs::read(&args[3]).unwrap(), DecodeLimits::default())
        .expect("candidate decodes");
    let repair = Animation::decode(&std::fs::read(&args[4]).unwrap(), DecodeLimits::default())
        .expect("repair decodes");
    assert_eq!(source.canvas(), candidate.canvas(), "canvas differs");
    assert_eq!(source.repeat(), candidate.repeat(), "repeat differs");
    assert_eq!(
        source.frame_count(),
        candidate.frame_count(),
        "frame count differs"
    );
    assert_eq!(source.canvas(), repair.canvas(), "repair canvas differs");
    assert_eq!(source.repeat(), repair.repeat(), "repair repeat differs");
    assert_eq!(
        source.frame_count(),
        repair.frame_count(),
        "repair frame count differs"
    );
    let selected: Vec<usize> = args[5]
        .split(',')
        .map(|part| {
            part.parse::<usize>()
                .expect("frame numbers must be one-based")
        })
        .collect();
    let (width, height) = source.canvas();
    let mut builder = Animation::builder(width, height).repeat(source.repeat());
    for frame in 0..source.frame_count() {
        let (_, delay) = source.frame(frame).expect("frame in range");
        let (mapped, mapped_delay) = candidate.frame(frame).expect("frame in range");
        let (fixed, fixed_delay) = repair.frame(frame).expect("frame in range");
        assert_eq!(delay, mapped_delay, "frame {} delay differs", frame + 1);
        assert_eq!(
            delay,
            fixed_delay,
            "repair frame {} delay differs",
            frame + 1
        );
        let pixels = if selected.contains(&(frame + 1)) {
            fixed
        } else {
            mapped
        };
        builder
            .push_pixels(pixels.to_vec(), delay)
            .expect("push frame");
    }
    let mixed = builder.finish().expect("finish animation");
    let output = tinygif::encode(&mixed, &Options::new(Fidelity::Exact)).expect("Exact encodes");
    std::fs::write(&args[6], &output.bytes).expect("write output");
    let verdict = Ssimulacra2Judge::new(&source, target)
        .expect("judge")
        .assess(&output.bytes)
        .expect("assess");
    println!("{}\t{verdict:?}", output.bytes.len());
}

fn sweep(ks: &[f64], paths: &[PathBuf]) {
    println!("file\tk\tbytes\tmean\tworst\tencode_ms\tjudge_ms\tencode_cpu_ms\tjudge_cpu_ms");
    for path in paths {
        let source = Animation::decode(&std::fs::read(path).unwrap(), DecodeLimits::default())
            .expect("decodes");
        let options = Options::new(Fidelity::Exact).effort(effort());
        let Some(session) = Session::new(&source, &options) else {
            continue;
        };
        let judge = match Ssimulacra2Judge::new(&source, 75.0) {
            Ok(judge) => judge,
            Err(error) => {
                println!("{}\tskipped: {error}", name(path));
                continue;
            }
        };
        for &k in ks {
            let cpu_before = cpu_seconds();
            let started = Instant::now();
            let bytes = session.encode_at(k as u16).expect("encodes");
            let encode_ms = started.elapsed().as_secs_f64() * 1000.0;
            let encode_cpu_ms = (cpu_seconds() - cpu_before) * 1000.0;
            let cpu_before = cpu_seconds();
            let started = Instant::now();
            let verdict = judge.assess(&bytes).expect("judges");
            let judge_ms = started.elapsed().as_secs_f64() * 1000.0;
            let judge_cpu_ms = (cpu_seconds() - cpu_before) * 1000.0;
            let (mean, worst) = match verdict {
                Verdict::Scored { mean, worst, .. } => {
                    (format!("{mean:.2}"), format!("{worst:.2}"))
                }
                Verdict::Fail(f) => (format!("{f:?}"), String::new()),
            };
            println!(
                "{}\t{k}\t{}\t{mean}\t{worst}\t{encode_ms:.0}\t{judge_ms:.0}\t{encode_cpu_ms:.0}\t{judge_cpu_ms:.0}",
                name(path),
                bytes.len()
            );
            if let Ok(dir) = std::env::var("TINYGIF_OUT_DIR") {
                let file = format!("{dir}/{}-k{k}.gif", name(path).trim_end_matches(".gif"));
                std::fs::write(file, &bytes).unwrap();
            }
        }
    }
}

fn run(targets: &[f64], paths: &[PathBuf]) {
    println!("file\tT\texact\tbytes\tmode\tmean\tworst\tencodes\tjudged\twall_s\tcpu_s\test_mib");
    for path in paths {
        let input = std::fs::read(path).unwrap();
        let source = Animation::decode(&input, DecodeLimits::default()).expect("decodes");
        let exact = tinygif::encode(&source, &Options::new(Fidelity::Exact))
            .map(|o| o.bytes.len())
            .unwrap_or(0);
        for &target in targets {
            let started = Instant::now();
            let cpu_before = cpu_seconds();
            let result = tinygif::encode(
                &source,
                &Options::new(if source.canvas().0 < 8 || source.canvas().1 < 8 {
                    Fidelity::Exact
                } else {
                    Fidelity::perceptual(target)
                })
                .effort(effort()),
            );
            let wall = started.elapsed().as_secs_f64();
            let cpu = cpu_seconds() - cpu_before;
            match result {
                Ok(out) => {
                    if let Ok(dir) = std::env::var("TINYGIF_OUT_DIR") {
                        let file = format!(
                            "{dir}/{}-t{target}.gif",
                            name(path).trim_end_matches(".gif")
                        );
                        std::fs::write(file, &out.bytes).unwrap();
                    }
                    let (mean, worst) = match out.verdict {
                        Some(Verdict::Scored { mean, worst, .. }) => {
                            (format!("{mean:.2}"), format!("{worst:.2}"))
                        }
                        _ => ("-".into(), "-".into()),
                    };
                    let mode = match out.mode {
                        ModeUsed::Exact => "exact",
                        _ => "rd",
                    };
                    println!(
                        "{}\t{target}\t{exact}\t{}\t{mode}\t{mean}\t{worst}\t{}\t{}\t{wall:.6}\t{cpu:.6}\t{:.1}",
                        name(path),
                        out.bytes.len(),
                        out.encodes,
                        out.judged,
                        estimate_mib(&source, input.len())
                    );
                }
                Err(Error::NotReached { best, .. }) => {
                    let (b, v) = best
                        .map(|o| (o.bytes.len(), format!("{:?}", o.verdict)))
                        .unwrap_or((0, "-".into()));
                    println!(
                        "{}\t{target}\t{exact}\t{b}\tNOT_REACHED\t{v}\t\t\t\t{wall:.2}",
                        name(path)
                    );
                }
                Err(error) => println!("{}\t{target}\tERROR {error}", name(path)),
            }
        }
    }
}
