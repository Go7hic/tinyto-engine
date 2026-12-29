//! Prints Exact output bytes against input bytes for the GIFs named on the command line (a
//! directory stands for the GIFs in it; with no arguments, the fixtures of the repository), with
//! the time each encode took and the size `memory_estimate` gives for the file.
//!
//! `cargo run --release -p tinygif --example exact_report -- a.gif b.gif`
//!
//! With `TINYGIF_OUT_DIR` set, the encoded files are written there too.

use std::path::{Path, PathBuf};
use std::time::Instant;

use tinygif::{Animation, DecodeLimits, Fidelity, Options};

fn default_paths() -> Vec<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = Vec::new();
    if let Ok(entries) = std::fs::read_dir(manifest.join("tests/fixtures")) {
        for entry in entries.flatten() {
            if entry.path().extension().is_some_and(|e| e == "gif") {
                paths.push(entry.path());
            }
        }
    }
    paths.sort();
    paths
}

fn main() {
    // A directory argument stands for the GIFs in it.
    let mut paths: Vec<PathBuf> = Vec::new();
    for arg in std::env::args().skip(1).map(PathBuf::from) {
        if arg.is_dir() {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(&arg)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "gif"))
                .collect();
            inside.sort();
            paths.extend(inside);
        } else {
            paths.push(arg);
        }
    }
    if paths.is_empty() {
        paths = default_paths();
    }
    println!(
        "{:<28} {:>10} {:>10} {:>8} {:>8} {:>10}",
        "file", "input", "exact", "ratio", "ms", "est MiB"
    );
    for path in paths {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(&path).unwrap();
        let source = match Animation::decode(&bytes, DecodeLimits::default()) {
            Ok(source) => source,
            Err(error) => {
                println!("{name:<28} decode failed: {error}");
                continue;
            }
        };
        let started = Instant::now();
        match tinygif::encode(&source, &Options::new(Fidelity::Exact)) {
            Ok(outcome) => {
                if let Some(dir) = std::env::var_os("TINYGIF_OUT_DIR") {
                    std::fs::write(Path::new(&dir).join(&name), &outcome.bytes).unwrap();
                }
                let shape = tinygif::Shape {
                    width: source.canvas().0,
                    height: source.canvas().1,
                    frames: source.frame_count() as u32,
                    input_bytes: bytes.len() as u64,
                };
                let estimate = tinygif::memory_estimate(&shape, &Options::new(Fidelity::Exact));
                println!(
                    "{name:<28} {:>10} {:>10} {:>7.1}% {:>8} {:>10.1}",
                    bytes.len(),
                    outcome.bytes.len(),
                    100.0 * outcome.bytes.len() as f64 / bytes.len() as f64,
                    started.elapsed().as_millis(),
                    estimate as f64 / 1048576.0
                )
            }
            Err(error) => println!("{name:<28} encode failed: {error}"),
        }
    }
}
