//! Independently check bytes produced by the real browser, not a native re-encode.
#![cfg(feature = "judge")]

mod support;

use std::path::Path;
use tinygif::{Animation, DecodeLimits, Judge, Ssimulacra2Judge};

fn masks(bytes: &[u8]) -> Vec<(Vec<u8>, u64)> {
    let mut masks: Vec<(Vec<u8>, u64)> = Vec::new();
    for (pixels, duration) in support::continuous_timeline(bytes, 3) {
        let mask: Vec<u8> = pixels.iter().map(|pixel| pixel[3]).collect();
        if let Some((_, previous_duration)) = masks.last_mut().filter(|(p, _)| *p == mask) {
            *previous_duration += duration;
        } else {
            masks.push((mask, duration));
        }
    }
    masks
}

#[test]
#[ignore = "first run wasm/tests/browser.mjs, then set TINYGIF_WASM_RESULTS to its manifest.tsv"]
fn browser_outputs_preserve_playback_and_pass_native_quality() {
    let manifest = std::env::var("TINYGIF_WASM_RESULTS").expect("set TINYGIF_WASM_RESULTS");
    let manifest = std::fs::read_to_string(manifest).unwrap();
    let mut rows = manifest.lines();
    assert_eq!(rows.next(), Some("source\toutput\tmode\ttarget"));
    let mut exact = 0;
    let mut lossy = 0;
    for row in rows {
        let columns: Vec<_> = row.split('\t').collect();
        assert_eq!(columns.len(), 4, "{row}");
        let input = std::fs::read(Path::new(columns[0])).unwrap();
        let output = std::fs::read(Path::new(columns[1])).unwrap();
        assert!(output.len() <= input.len(), "{row}");
        if columns[2] == "original" {
            // One bundled interlaced input intentionally exposes gif::read_next_frame's
            // row-boundary bug. Byte equality proves preservation without that reader.
            assert_eq!(input, output, "{row}");
            exact += 1;
            continue;
        }
        let source_playback = support::oracle::compose(&input)
            .unwrap_or_else(|error| panic!("source {row}: {error}"));
        let output_playback = support::oracle::compose(&output)
            .unwrap_or_else(|error| panic!("output {row}: {error}"));
        assert_eq!(
            (
                source_playback.width,
                source_playback.height,
                source_playback.repeat
            ),
            (
                output_playback.width,
                output_playback.height,
                output_playback.repeat
            ),
            "{row}"
        );
        match columns[2] {
            "exact" => {
                assert_eq!(
                    support::continuous_timeline(&input, 3),
                    support::continuous_timeline(&output, 3),
                    "{row}"
                );
                exact += 1;
            }
            "lossy" => {
                assert_eq!(masks(&input), masks(&output), "{row}");
                let target = columns[3].parse::<f64>().unwrap();
                let source = Animation::decode(&input, DecodeLimits::default()).unwrap();
                let judge = Ssimulacra2Judge::new(&source, target).unwrap();
                let verdict = judge.assess(&output).unwrap();
                assert!(verdict.passes(), "{row}: {verdict:?}");
                assert_eq!(
                    judge.frames_below(&output, target - 10.0, None).unwrap(),
                    Some(Vec::new()),
                    "{row}: an unsampled frame missed the quality allowance"
                );
                lossy += 1;
            }
            mode => panic!("Unknown output mode {mode}"),
        }
    }
    assert!(exact > 0 && lossy > 0, "Manifest must exercise both modes");
    eprintln!("Browser outputs verified: {exact} exact/original, {lossy} lossy");
}
