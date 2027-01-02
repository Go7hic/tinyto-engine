use super::*;

#[test]
fn raw_u16_roundtrip_1ch_and_3ch() {
    for (w, h, ch, bps, cfa) in [
        (16usize, 16usize, 3u8, 8u8, false),
        (128, 96, 1, 8, false),
        (128, 96, 1, 12, true),
        (256, 192, 3, 12, false),
        (128, 128, 3, 16, false),
        (256, 256, 1, 14, true),
    ] {
        let mut samples = vec![0u16; w * h * usize::from(ch)];
        let max_v = ((1u32 << bps) - 1) as u16;
        for y in 0..h {
            for x in 0..w {
                if ch == 1 {
                    // Realistic Bayer-like pattern with distinct R/G/B gains + smooth & noisy halves.
                    let base = if cfa {
                        match (y & 1, x & 1) {
                            (0, 0) => 900,  // R
                            (1, 1) => 700,  // B
                            _ => 1800,      // G
                        }
                    } else {
                        1200
                    };
                    let grad = ((x * 5 + y * 3) as u32) & 0x3ff;
                    let noise = if x > w / 2 {
                        ((x * 131 + y * 97) & 63) as u32
                    } else {
                        ((x * 7 + y * 5) & 3) as u32
                    };
                    samples[y * w + x] = ((base + grad + noise) as u16).min(max_v);
                } else {
                    let base = ((x * 9 + y * 7) as u32) % u32::from(max_v / 2 + 1);
                    let noise = if x > w / 2 { ((x * 73 + y * 41) & 31) as u32 } else { 0 };
                    let idx = (y * w + x) * 3;
                    samples[idx] = (base + noise).min(u32::from(max_v)) as u16;
                    samples[idx + 1] = (base * 3 / 2 + noise).min(u32::from(max_v)) as u16;
                    samples[idx + 2] = (base / 2 + noise).min(u32::from(max_v)) as u16;
                }
            }
        }
        let encoded = encode_lossless_u16(&samples, w as u32, h as u32, ch, bps, cfa).unwrap();
        let decoded = decode_lossless_u16(&encoded)
            .unwrap_or_else(|e| panic!("failed w={w} h={h} ch={ch} bps={bps} cfa={cfa}: {e:?}"));
        assert_eq!(decoded.samples, samples);
    }
}

#[test]
fn ma_tree_single_nonzero_predictor_and_many_leaves_roundtrip() {
    // Build a valid BST-ordered 16-leaf binary tree (15 splits + 16 leaves -> fields.len() = 110 >= 64)
    // where EVERY leaf uses the same non-zero predictor (Weighted = 6). This specifically
    // triggers `write_tree`'s 4-context separated prefix code with a single non-zero symbol
    // (`hskip=1, nsym=1, sym=6`) in context 2, and verifies both our decoder and libjxl `djxl`.
    // BFS-ordered thresholds of a balanced BST over [-700, -600, ..., +700] (note high > thresh,
    // low <= thresh, so high child gets the upper half and low child gets the lower half):
    const BST_THRESHS: [i32; 15] = [
        0,
        400, -400,
        600, 200, -200, -600,
        700, 500, 300, 100, -100, -300, -500, -700,
    ];
    let mut nodes = Vec::new();
    for (i, &thresh) in BST_THRESHS.iter().enumerate() {
        nodes.push(MaNode::Split {
            prop: 15,
            thresh,
            high: 2 * i + 1,
            low: 2 * i + 2,
        });
    }
    for leaf in 0..16usize {
        nodes.push(MaNode::Leaf {
            pred: RawPredictor::Weighted,
            ctx: leaf,
        });
    }
    let tree = MaTree {
        nodes,
        num_leaves: 16,
        uses_weighted: true,
    };
    let (fields, _) = tree.to_bfs_fields();
    assert!(fields.len() >= 64);

    let w = 128usize;
    let h = 96usize;
    let samples: Vec<u16> = (0..w * h)
        .map(|i| ((i * 37 + (i / w) * 19) % 16384) as u16)
        .collect();
    let planes = vec![samples.iter().map(|&v| i32::from(v)).collect()];
    let encoded = encode_with_tree(
        &planes,
        w,
        h,
        1,
        w,
        h,
        14,
        RctMode::Identity,
        &tree,
        128,
    );
    let decoded = decode_lossless_u16(&encoded).expect("16-leaf single-predictor tree must decode");
    assert_eq!(decoded.samples, samples);
    assert_djxl_matches(&encoded, &samples, w, h, 1, 14);
}

fn assert_djxl_matches(
    jxl: &[u8],
    expected: &[u16],
    w: usize,
    h: usize,
    ch: usize,
    bps: u8,
) {
    let Ok(djxl) = std::env::var("TINYIMG_DJXL") else {
        return;
    };
    let tmp_dir = std::env::temp_dir().join(format!(
        "tinyjxl_raw_djxl_{}_{}_{}_{}_{}",
        std::process::id(),
        w,
        h,
        ch,
        bps
    ));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let in_path = tmp_dir.join("in.jxl");
    let ext = if ch == 1 { "pgm" } else { "ppm" };
    let out_path = tmp_dir.join(format!("out.{ext}"));
    std::fs::write(&in_path, jxl).unwrap();
    let status = std::process::Command::new(&djxl)
        .arg(&in_path)
        .arg(&out_path)
        .status()
        .expect("spawn TINYIMG_DJXL");
    assert!(status.success(), "djxl failed on {w}x{h} ch={ch} bps={bps}");
    let pnm = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Parse binary P5/P6 PNM header (magic, width, height, maxval).
    let mut tokens = Vec::new();
    let mut pos = 0usize;
    while tokens.len() < 4 && pos < pnm.len() {
        while pos < pnm.len() && pnm[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < pnm.len() && pnm[pos] == b'#' {
            while pos < pnm.len() && pnm[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < pnm.len() && !pnm[pos].is_ascii_whitespace() {
            pos += 1;
        }
        tokens.push(std::str::from_utf8(&pnm[start..pos]).unwrap().to_string());
        if tokens.len() == 4 {
            pos += 1; // single whitespace delimiter before binary payload
        }
    }
    assert_eq!(tokens[0], if ch == 1 { "P5" } else { "P6" });
    assert_eq!(tokens[1].parse::<usize>().unwrap(), w);
    assert_eq!(tokens[2].parse::<usize>().unwrap(), h);
    let maxval = tokens[3].parse::<u32>().unwrap();
    let payload = &pnm[pos..];
    let mut actual = Vec::with_capacity(w * h * ch);
    if maxval > 255 {
        assert_eq!(payload.len(), w * h * ch * 2);
        for pair in payload.chunks_exact(2) {
            actual.push(u16::from_be_bytes([pair[0], pair[1]]));
        }
    } else {
        assert_eq!(payload.len(), w * h * ch);
        for &b in payload {
            actual.push(u16::from(b));
        }
    }
    assert_eq!(
        actual, expected,
        "djxl output mismatch for {w}x{h} ch={ch} bps={bps}"
    );
}

#[test]
fn raw_u16_matches_external_djxl_when_configured() {
    if std::env::var("TINYIMG_DJXL").is_err() {
        return;
    }
    for (w, h, ch, bps, cfa) in [
        (256usize, 256usize, 1u8, 14u8, true),
        (480, 416, 1, 14, true),
        (256, 192, 3, 12, false),
        (128, 128, 3, 16, false),
        (64, 64, 1, 12, true),
        (18, 10, 1, 14, true),
    ] {
        let max_v = ((1u32 << bps) - 1) as u16;
        let mut samples = vec![0u16; w * h * usize::from(ch)];
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (w as u64);
        for y in 0..h {
            for x in 0..w {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = ((rng >> 48) as u32) & 0x3F;
                if ch == 1 {
                    let base = if cfa {
                        match (y & 1, x & 1) {
                            (0, 0) => 1200,
                            (1, 1) => 800,
                            _ => 2400,
                        }
                    } else {
                        1500
                    };
                    let grad = ((x * 11 + y * 7) as u32) & 0x7FF;
                    samples[y * w + x] = ((base + grad + noise) as u16).min(max_v);
                } else {
                    let i = (y * w + x) * 3;
                    let g = (((x * 13 + y * 9) as u32) + noise).min(u32::from(max_v)) as u16;
                    samples[i] = g.saturating_add(120).min(max_v);
                    samples[i + 1] = g;
                    samples[i + 2] = g.saturating_sub(90);
                }
            }
        }
        let encoded = encode_lossless_u16(&samples, w as u32, h as u32, ch, bps, cfa).unwrap();
        let decoded = decode_lossless_u16(&encoded).unwrap();
        assert_eq!(decoded.samples, samples);
        assert_djxl_matches(&encoded, &samples, w, h, usize::from(ch), bps);
    }
    // Constant tiles (all 0 and all 1000)
    for fill in [0u16, 1000u16, 65535u16] {
        let samples = vec![fill; 64 * 64];
        let encoded = encode_lossless_u16(&samples, 64, 64, 1, 16, true).unwrap();
        let decoded = decode_lossless_u16(&encoded).unwrap();
        assert_eq!(decoded.samples, samples);
        assert_djxl_matches(&encoded, &samples, 64, 64, 1, 16);
    }

    // Explicitly force cross-channel properties `18` (|ch0_err| on c=1) and `22` (|ch0_err| on c=2)
    // on a 3-channel 12-bit YCoCg image and verify both internal decode and libjxl `djxl`.
    let (w, h) = (96usize, 64usize);
    let mut rgb12 = vec![0u16; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let edge = if x > w / 2 { 2400 } else { 600 };
            let i = (y * w + x) * 3;
            rgb12[i] = (edge + ((x * 7 + y * 5) & 127)) as u16;
            rgb12[i + 1] = (edge + 200 + ((x * 3 + y * 11) & 127)) as u16;
            rgb12[i + 2] = (edge.saturating_sub(150) + ((x * 5 + y * 9) & 127)) as u16;
        }
    }
    let planes = transform_planes(&rgb12, w, h, 3, RctMode::YCoCg);
    let xch_tree = MaTree {
        nodes: vec![
            MaNode::Split { prop: 0, thresh: 0, high: 1, low: 2 },
            MaNode::Split { prop: 0, thresh: 1, high: 3, low: 4 },
            MaNode::Leaf { pred: RawPredictor::Weighted, ctx: 0 }, // c=0
            MaNode::Split { prop: 22, thresh: 32, high: 5, low: 6 }, // c=2 splits on |ch0_err|
            MaNode::Split { prop: 18, thresh: 32, high: 7, low: 8 }, // c=1 splits on |ch0_err|
            MaNode::Leaf { pred: RawPredictor::Gradient, ctx: 1 },
            MaNode::Leaf { pred: RawPredictor::Weighted, ctx: 2 },
            MaNode::Leaf { pred: RawPredictor::Gradient, ctx: 3 },
            MaNode::Leaf { pred: RawPredictor::Weighted, ctx: 4 },
        ],
        num_leaves: 5,
        uses_weighted: true,
    };
    let enc_xch = encode_with_tree(&planes, w, h, 3, w, h, 12, RctMode::YCoCg, &xch_tree, 128);
    let dec_xch = decode_lossless_u16(&enc_xch).unwrap();
    assert_eq!(dec_xch.samples, rgb12);
    assert_djxl_matches(&enc_xch, &rgb12, w, h, 3, 12);
}
