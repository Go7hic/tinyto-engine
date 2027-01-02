use super::*;

#[inline(always)]
pub(super) fn squeeze_tendency(left: i64, mid: i64, right: i64) -> i64 {
    let direction = (left - right).signum();
    if !(left.min(right)..=left.max(right)).contains(&mid) {
        return 0;
    }
    let a = (left - mid).abs();
    let b = (mid - right).abs();
    let ideal = (4 * a + 3 * b + 6) / 12;
    let toward_left = 2 * a + 1;
    let toward_right = 2 * b;
    let limited = ideal.min(toward_left);
    direction * if limited + (limited & 1) > toward_right { toward_right } else { limited }
}

pub(super) fn squeeze_h_forward(plane: &[i32], width: usize, height: usize) -> (Vec<i32>, Vec<i32>) {
    let hw = width / 2;
    let mut avg = vec![0i32; hw * height];
    let mut res = vec![0i32; hw * height];
    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        let a_row = &mut avg[y * hw..(y + 1) * hw];
        for x in 0..hw {
            let a = i64::from(row[x * 2]);
            let b = i64::from(row[x * 2 + 1]);
            a_row[x] = (a - (a - b) / 2) as i32;
        }
        let r_row = &mut res[y * hw..(y + 1) * hw];
        let mut prev = i64::from(a_row[0]);
        for x in 0..hw {
            let a = i64::from(row[x * 2]);
            let b = i64::from(row[x * 2 + 1]);
            let mean = i64::from(a_row[x]);
            let next = i64::from(a_row[(x + 1).min(hw - 1)]);
            let t = squeeze_tendency(prev, mean, next);
            r_row[x] = ((a - b) - t) as i32;
            prev = b;
        }
    }
    (avg, res)
}

pub(super) fn squeeze_v_forward(plane: &[i32], width: usize, height: usize) -> (Vec<i32>, Vec<i32>) {
    let hh = height / 2;
    let mut avg = vec![0i32; width * hh];
    let mut res = vec![0i32; width * hh];
    for x in 0..width {
        for y in 0..hh {
            let a = i64::from(plane[(y * 2) * width + x]);
            let b = i64::from(plane[(y * 2 + 1) * width + x]);
            avg[y * width + x] = (a - (a - b) / 2) as i32;
        }
        let mut prev = i64::from(avg[x]);
        for y in 0..hh {
            let a = i64::from(plane[(y * 2) * width + x]);
            let b = i64::from(plane[(y * 2 + 1) * width + x]);
            let mean = i64::from(avg[y * width + x]);
            let next = i64::from(avg[(y + 1).min(hh - 1) * width + x]);
            let t = squeeze_tendency(prev, mean, next);
            res[y * width + x] = ((a - b) - t) as i32;
            prev = b;
        }
    }
    (avg, res)
}

pub(super) fn squeeze_h_inverse(avg: &[i32], res: &[i32], width: usize, height: usize) -> Vec<i32> {
    let hw = width / 2;
    let mut out = vec![0i32; width * height];
    for y in 0..height {
        let a_row = &avg[y * hw..(y + 1) * hw];
        let r_row = &res[y * hw..(y + 1) * hw];
        let o_row = &mut out[y * width..(y + 1) * width];
        let mut prev = i64::from(a_row[0]);
        for x in 0..hw {
            let mean = i64::from(a_row[x]);
            let next = i64::from(a_row[(x + 1).min(hw - 1)]);
            let diff = i64::from(r_row[x]) + squeeze_tendency(prev, mean, next);
            let first = mean + diff / 2;
            let second = first - diff;
            o_row[x * 2] = first as i32;
            o_row[x * 2 + 1] = second as i32;
            prev = second;
        }
    }
    out
}

pub(super) fn squeeze_v_inverse(avg: &[i32], res: &[i32], width: usize, height: usize) -> Vec<i32> {
    let hh = height / 2;
    let mut out = vec![0i32; width * height];
    for x in 0..width {
        let mut prev = i64::from(avg[x]);
        for y in 0..hh {
            let mean = i64::from(avg[y * width + x]);
            let next = i64::from(avg[(y + 1).min(hh - 1) * width + x]);
            let diff = i64::from(res[y * width + x]) + squeeze_tendency(prev, mean, next);
            let first = mean + diff / 2;
            let second = first - diff;
            out[(y * 2) * width + x] = first as i32;
            out[(y * 2 + 1) * width + x] = second as i32;
            prev = second;
        }
    }
    out
}

/// Decompose an even-dimensioned 1-channel Bayer plane into 4 phase-aligned `(W/2) x (H/2)` bands
/// matching ISO/IEC 18181-1 in-place Squeeze order: `[LL, HL, LH, HH]`.
pub(super) fn bayer_squeeze_forward(samples: &[u16], width: usize, height: usize) -> Vec<Vec<i32>> {
    let raw: Vec<i32> = samples.iter().map(|&s| i32::from(s)).collect();
    let (h_avg, h_res) = squeeze_h_forward(&raw, width, height);
    let hw = width / 2;
    let (ll, lh) = squeeze_v_forward(&h_avg, hw, height);
    let (hl, hh) = squeeze_v_forward(&h_res, hw, height);
    vec![ll, hl, lh, hh]
}

pub(super) fn bayer_squeeze_inverse(bands: &[Vec<i32>], width: usize, height: usize) -> Vec<u16> {
    let hw = width / 2;
    let h_avg = squeeze_v_inverse(&bands[0], &bands[2], hw, height);
    let h_res = squeeze_v_inverse(&bands[1], &bands[3], hw, height);
    let full = squeeze_h_inverse(&h_avg, &h_res, width, height);
    full.into_iter().map(|v| v as u16).collect()
}

pub(super) fn transform_planes(
    samples: &[u16],
    width: usize,
    height: usize,
    channels: usize,
    rct: RctMode,
) -> Vec<Vec<i32>> {
    let area = width * height;
    let mut planes = vec![vec![0i32; area]; channels];
    if channels == 1 {
        for (dst, &s) in planes[0].iter_mut().zip(samples) {
            *dst = i32::from(s);
        }
        return planes;
    }
    for (idx, px) in samples.chunks_exact(3).enumerate() {
        let r = i32::from(px[0]);
        let g = i32::from(px[1]);
        let b = i32::from(px[2]);
        let [c0, c1, c2] = match rct {
            RctMode::Identity => [r, g, b],
            RctMode::YCoCg => {
                let co = r - b;
                let mid = b + (co >> 1);
                let cg = g - mid;
                [mid + (cg >> 1), co, cg]
            }
            RctMode::SubtractGreen => [g, b - g, r - g],
            RctMode::BayerSqueeze => unreachable!("BayerSqueeze uses bayer_squeeze_forward"),
        };
        planes[0][idx] = c0;
        planes[1][idx] = c1;
        planes[2][idx] = c2;
    }
    planes
}

pub(super) fn write_raw_image_header(
    out: &mut BitWriter,
    width: usize,
    height: usize,
    channels: usize,
    bits_per_sample: u8,
) {
    out.put(0x0aff, 16);
    out.put(0, 1); // Explicit dimensions.
    dimension(out, height);
    out.put(0, 3); // No aspect ratio shortcut.
    dimension(out, width);
    out.put(0, 1); // Explicit ImageMetadata.
    out.put(0, 1); // No extra_fields.
    out.put(0, 1); // Integer bit_depth (floating_point_sample = false).
    match bits_per_sample {
        8 => out.put(0, 2),
        10 => out.put(1, 2),
        12 => out.put(2, 2),
        b => {
            out.put(3, 2);
            out.put(u16::from(b - 1), 6);
        }
    }
    out.put(0, 1); // modular_16bit_sufficient = false (use 32-bit Modular intermediates).
    out.put(0, 2); // num_extra_channels = 0.
    out.put(0, 1); // xyb_encoded = false (exact lossless).

    if channels == 3 {
        out.put(1, 1); // Default sRGB ColorEncoding (3 channels).
    } else {
        // Explicit kGrey ColorEncoding (1 channel).
        out.put(0, 1); // all_default = false
        out.put(0, 1); // want_icc = false
        out.put(1, 2); // colour_space = Enum(1) = kGrey
        out.put(1, 2); // white_point = Enum(1) = kD65
        out.put(0, 1); // have_gamma = false
        out.put(2, 2); // transfer_function = Enum(13) = kSRGB
        out.put(11, 4);
        out.put(1, 2); // rendering_intent = Enum(1) = kRelative
    }
    out.put(0, 2); // extensions = 0.
    out.put(1, 1); // default_transform_data = true.
    out.align();
}

pub(super) fn write_raw_frame_header(out: &mut BitWriter, group_size: usize) {
    out.put(0, 1); // Explicit frame header.
    out.put(0, 2); // Regular frame.
    out.put(1, 1); // Modular encoding.
    out.put(0, 2); // Default flags = 0.
    out.put(0, 1); // do_YCbCr = false.
    out.put(0, 2); // upsampling = 1x.
    out.put((group_size / 128).ilog2() as u16, 2);
    write_still_frame_tail(out, false, false, 0);
}

pub(super) fn write_raw_modular_header(out: &mut BitWriter, rct: RctMode) {
    out.put(1, 1); // use_global_tree = true.
    out.put(1, 1); // wp_default = true.
    match rct {
        RctMode::Identity => {
            out.put(0, 2); // nb_transforms = 0.
        }
        RctMode::YCoCg => {
            out.put(1, 2); // nb_transforms = 1.
            out.put(0, 2); // id = 0 (RCT).
            out.put(0, 5); // begin_c = 0.
            out.put(0, 2); // rct_type = 6 (YCoCg).
        }
        RctMode::SubtractGreen => {
            out.put(1, 2); // nb_transforms = 1.
            out.put(0, 2); // id = 0 (RCT).
            out.put(0, 5); // begin_c = 0.
            out.put(2, 2); // rct_type = 10.
            out.put(8, 4);
        }
        RctMode::BayerSqueeze => {
            out.put(1, 2); // nb_transforms = 1.
            out.put(2, 2); // id = 2 (Squeeze).
            out.put(1, 2); // num_squeezes = 1 + u(4) -> 2 squeezes.
            out.put(1, 4);
            // Step 0: horizontal, in_place, begin_c = 0, num_c = 1.
            out.put(1, 1);
            out.put(1, 1);
            out.put(0, 5);
            out.put(0, 2);
            // Step 1: vertical, in_place, begin_c = 0, num_c = 2.
            out.put(0, 1);
            out.put(1, 1);
            out.put(0, 5);
            out.put(1, 2);
        }
    }
}

pub(super) fn slice_entropy_bits(counts: &[u32], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let t = f64::from(total);
    let mut bits = t * t.log2();
    for &c in counts {
        if c > 1 {
            let cf = f64::from(c);
            bits -= cf * cf.log2();
        }
    }
    bits
}

/// Greedily cluster MA tree leaves into at most `max_clusters` rANS histograms (and merge any
/// pair whose entropy increase is cheaper than an extra ANS distribution header).
pub(super) fn cluster_histograms(leaf_counts: &[[u32; TRAIN_ALPHA]], max_clusters: usize) -> (Vec<usize>, usize) {
    let n = leaf_counts.len();
    if n <= 1 {
        return (vec![0; n], 1);
    }

    struct Cluster {
        members: Vec<usize>,
        counts: [u32; TRAIN_ALPHA],
        total: u32,
        entropy: f64,
    }

    let mut clusters: Vec<Cluster> = Vec::with_capacity(n);
    let mut empty_leaves: Vec<usize> = Vec::new();
    for (leaf, counts) in leaf_counts.iter().enumerate() {
        let total: u32 = counts.iter().sum();
        if total == 0 {
            empty_leaves.push(leaf);
        } else {
            let entropy = slice_entropy_bits(counts, total);
            clusters.push(Cluster {
                members: vec![leaf],
                counts: *counts,
                total,
                entropy,
            });
        }
    }
    if clusters.is_empty() {
        return (vec![0; n], 1);
    }

    while clusters.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_delta = f64::INFINITY;
        let mut best_merged_entropy = 0.0f64;

        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let merged_total = clusters[a].total + clusters[b].total;
                let mut merged = [0u32; TRAIN_ALPHA];
                for i in 0..TRAIN_ALPHA {
                    merged[i] = clusters[a].counts[i] + clusters[b].counts[i];
                }
                let ent = slice_entropy_bits(&merged, merged_total);
                let delta = ent - (clusters[a].entropy + clusters[b].entropy);
                if delta < best_delta {
                    best_delta = delta;
                    best_pair = (a, b);
                    best_merged_entropy = ent;
                }
            }
        }

        if clusters.len() > max_clusters || best_delta < CLUSTER_MERGE_PENALTY_BITS {
            let (a, b) = best_pair;
            let removed = clusters.swap_remove(b);
            let dst = &mut clusters[a];
            dst.members.extend(removed.members);
            for i in 0..TRAIN_ALPHA {
                dst.counts[i] += removed.counts[i];
            }
            dst.total += removed.total;
            dst.entropy = best_merged_entropy;
        } else {
            break;
        }
    }

    let mut ctx_map = vec![0usize; n];
    for (cl, cluster) in clusters.iter().enumerate() {
        for &leaf in &cluster.members {
            ctx_map[leaf] = cl;
        }
    }
    for leaf in empty_leaves {
        ctx_map[leaf] = 0;
    }
    (ctx_map, clusters.len())
}

pub(super) fn uint_supports_max(u: Uint, max_val: u32) -> bool {
    if max_val < (1u32 << u.0) {
        return true;
    }
    let log = max_val.ilog2() as u8;
    let width = log.saturating_sub(u.1 + u.2);
    if width > 15 {
        return false;
    }
    let (sym, _, _) = u.token(max_val as usize);
    sym < ALPHABET
}

pub(super) fn encode_with_tree(
    planes: &[Vec<i32>],
    img_width: usize,
    img_height: usize,
    img_channels: usize,
    plane_width: usize,
    plane_height: usize,
    bits_per_sample: u8,
    rct: RctMode,
    tree_in: &MaTree,
    group_size: usize,
) -> Vec<u8> {
    let coded_channels = planes.len();
    let single_group = img_width <= group_size && img_height <= group_size;
    let (tree_fields, tree) = tree_in.to_bfs_fields();
    let num_leaves = tree.num_leaves;

    let mut leaf_counts = vec![[0u32; TRAIN_ALPHA]; num_leaves];
    let mut group_coords = Vec::new();
    for gy in (0..plane_height).step_by(group_size) {
        for gx in (0..plane_width).step_by(group_size) {
            group_coords.push((gx, gy));
        }
    }

    let mut group_tokens: Vec<Vec<(u8, u32)>> = Vec::with_capacity(group_coords.len());
    for &(gx, gy) in &group_coords {
        let gw = group_size.min(plane_width - gx);
        let gh = group_size.min(plane_height - gy);
        let mut tokens = Vec::with_capacity(gw * gh * coded_channels);
        let mut sub_plane = vec![0i32; gw * gh];
        let mut ch0_sub: Vec<i32> = Vec::new();
        let mut ch0_err: Vec<i32> = Vec::new();
        for c in 0..coded_channels {
            for r in 0..gh {
                let src = (gy + r) * plane_width + gx;
                let dst = r * gw;
                sub_plane[dst..dst + gw].copy_from_slice(&planes[c][src..src + gw]);
            }
            let mut wp = tree.uses_weighted.then(|| Weighted32::new(gw));
            for r in 0..gh {
                for col in 0..gw {
                    let at = r * gw + col;
                    let cur = sub_plane[at];
                    let (cv, ce) = if c > 0 && !ch0_sub.is_empty() {
                        (ch0_sub[at], ch0_err[at])
                    } else {
                        (0, 0)
                    };
                    let (pctx, est) = sample_neighbors(&sub_plane, gw, col, r, c, wp.as_ref(), cv, ce);
                    let (pred, leaf_ctx) = tree.eval(pctx);
                    let p = pctx.predict(pred);
                    if let (Some(w), Some(e)) = (&mut wp, est) {
                        w.update(col, cur, &e);
                    }
                    let u = zigzag_encode(cur - p);
                    let (sym, _, _) = UINT_RAW.token(u);
                    leaf_counts[leaf_ctx][sym.min(TRAIN_ALPHA - 1)] += 1;
                    tokens.push((leaf_ctx as u8, u as u32));
                }
                if let Some(w) = &mut wp {
                    w.end_row();
                }
            }
            if c == 0 && coded_channels > 1 {
                ch0_sub = sub_plane.clone();
                ch0_err = compute_ref_grad_residuals(&sub_plane, gw, gh);
            }
        }
        group_tokens.push(tokens);
    }

    let (ctx_map, num_clusters) = cluster_histograms(&leaf_counts, MAX_CLUSTERS);

    // Measure per-cluster max value and evaluate candidate HybridUint configs in one pass.
    let mut cluster_max_u = vec![0u32; num_clusters];
    for tokens in &group_tokens {
        for &(leaf_ctx, u) in tokens {
            let cl = ctx_map[usize::from(leaf_ctx)];
            if u > cluster_max_u[cl] {
                cluster_max_u[cl] = u;
            }
        }
    }

    let mut cand_counts = vec![vec![vec![0u32; ALPHABET]; CANDIDATE_UINTS.len()]; num_clusters];
    let mut cand_extra = vec![[0u64; CANDIDATE_UINTS.len()]; num_clusters];
    let mut cluster_totals = vec![0u32; num_clusters];
    let mut allowed = vec![[false; CANDIDATE_UINTS.len()]; num_clusters];
    for cl in 0..num_clusters {
        for (ui, &u_cfg) in CANDIDATE_UINTS.iter().enumerate() {
            allowed[cl][ui] = uint_supports_max(u_cfg, cluster_max_u[cl]);
        }
    }
    for tokens in &group_tokens {
        for &(leaf_ctx, u) in tokens {
            let cl = ctx_map[usize::from(leaf_ctx)];
            cluster_totals[cl] += 1;
            for (ui, &u_cfg) in CANDIDATE_UINTS.iter().enumerate() {
                if allowed[cl][ui] {
                    let (sym, _, eb) = u_cfg.token(u as usize);
                    cand_counts[cl][ui][sym] += 1;
                    cand_extra[cl][ui] += u64::from(eb);
                }
            }
        }
    }

    let mut cluster_uints = Vec::with_capacity(num_clusters);
    let mut models = Vec::with_capacity(num_clusters);
    for cl in 0..num_clusters {
        let mut best_ui = 1usize; // Uint(4, 2, 0) default fallback
        let mut best_cost = f64::INFINITY;
        for (ui, _) in CANDIDATE_UINTS.iter().enumerate() {
            if !allowed[cl][ui] {
                continue;
            }
            let counts = &cand_counts[cl][ui];
            let distinct = counts.iter().filter(|&&c| c != 0).count();
            let cost = slice_entropy_bits(counts, cluster_totals[cl])
                + cand_extra[cl][ui] as f64
                + (distinct as f64) * 7.0;
            if cost < best_cost {
                best_cost = cost;
                best_ui = ui;
            }
        }
        cluster_uints.push(CANDIDATE_UINTS[best_ui]);
        models.push(AnsModel::new(&cand_counts[cl][best_ui]));
    }

    // Global modular section: default LF dequant, global MA tree, ANS distribution headers.
    let mut global = BitWriter::default();
    global.put(1, 1); // Default LF dequantization.
    global.put(1, 1); // Global modular tree present.
    write_tree(&tree_fields, &mut global);

    // Entropy coding header (ANS, no LZ77).
    global.put(0, 1); // use_lz77 = false.
    if num_leaves > 1 {
        global.put(1, 1); // simple context map (supports up to 8 clusters).
        let bits = (num_clusters - 1).checked_ilog2().map_or(0, |n| n as u8 + 1);
        global.put(u16::from(bits), 2);
        if bits > 0 {
            for &cl in &ctx_map {
                global.put(cl as u16, bits);
            }
        }
    }
    global.put(0, 1); // use_prefix_code = false (use rANS!).
    global.put(3, 2); // log_alpha_size = 5 + 3 = 8 (alphabet <= 256).
    for &u_cfg in &cluster_uints {
        u_cfg.header(&mut global);
    }
    for model in &models {
        model.header(&mut global);
    }
    write_raw_modular_header(&mut global, rct);

    let mut groups: Vec<Vec<u8>> = Vec::with_capacity(group_tokens.len());
    for tokens in group_tokens {
        let mut writer = if single_group {
            std::mem::take(&mut global)
        } else {
            let mut g = BitWriter::default();
            write_raw_modular_header(&mut g, RctMode::Identity);
            g
        };
        let mut enc = AnsEncoder::new();
        for &(leaf_ctx, u) in tokens.iter().rev() {
            let cl = ctx_map[usize::from(leaf_ctx)];
            let (sym, extra, extra_bits) = cluster_uints[cl].token(u as usize);
            enc.push(&models[cl], sym, extra, extra_bits);
        }
        enc.finish(&mut writer);
        writer.align();
        groups.push(writer.output);
    }

    // Assemble final bare JXL codestream.
    let mut header = BitWriter::default();
    write_raw_image_header(&mut header, img_width, img_height, img_channels, bits_per_sample);
    write_raw_frame_header(&mut header, group_size);
    if !single_group {
        global.align();
        toc_entry(&mut header, global.output.len());
        let lf_side = 8 * group_size;
        let lf_groups = img_width.div_ceil(lf_side) * img_height.div_ceil(lf_side);
        for _ in 0..=lf_groups {
            toc_entry(&mut header, 0);
        }
    }
    for g in &groups {
        toc_entry(&mut header, g.len());
    }
    header.align();

    let mut out = header.output;
    out.extend_from_slice(&global.output);
    for g in groups {
        out.extend_from_slice(&g);
    }
    out
}

pub(super) fn choose_group_size(width: usize, height: usize) -> usize {
    let max_side = width.max(height);
    if max_side <= 128 {
        128
    } else if max_side <= 256 {
        256
    } else if max_side <= 512 {
        512
    } else if max_side <= 1024 {
        1024
    } else {
        512
    }
}

pub(super) fn quick_rct_score(planes: &[Vec<i32>], width: usize, height: usize) -> f64 {
    let area = width * height;
    let stride = ((area / 4096).max(1)) | 1;
    let mut total_bits = 0.0f64;
    for plane in planes {
        let mut counts = [0u32; TRAIN_ALPHA];
        let mut extra = 0u64;
        let mut n = 0u32;
        let mut i = 0usize;
        while i < area {
            let y = i / width;
            let x = i % width;
            let w = if x > 0 { plane[i - 1] } else if y > 0 { plane[i - width] } else { 0 };
            let north = if y > 0 { plane[i - width] } else { w };
            let nw = if x > 0 && y > 0 { plane[i - width - 1] } else { w };
            let pred = (w + north - nw).clamp(w.min(north), w.max(north));
            let u = zigzag_encode(plane[i] - pred);
            let (sym, _, eb) = UINT_RAW.token(u);
            counts[sym.min(TRAIN_ALPHA - 1)] += 1;
            extra += u64::from(eb);
            n += 1;
            i += stride;
        }
        total_bits += entropy_cost_bits(&counts, n, extra);
    }
    total_bits
}

/// Encode an 8..=16-bit 1-channel (Gray/CFA) or 3-channel (RGB/LinearRaw) raster as a
/// bare JPEG XL Modular lossless codestream (`0xFF 0x0A ...`), training a multi-context MA tree
/// with Weighted/Gradient/Bayer predictors and racing Reversible Color Transforms.
pub fn encode_lossless_u16(
    samples: &[u16],
    width: u32,
    height: u32,
    channels: u8,
    bits_per_sample: u8,
    cfa_bayer: bool,
) -> Result<Vec<u8>, EncodeError> {
    let w = width as usize;
    let h = height as usize;
    let ch = usize::from(channels);
    if !(1..=MAX_SIDE).contains(&w)
        || !(1..=MAX_SIDE).contains(&h)
        || w.saturating_mul(h) > MAX_PIXELS
    {
        return Err(EncodeError::Dimensions);
    }
    if !matches!(ch, 1 | 3) || !(8..=16).contains(&bits_per_sample) {
        return Err(EncodeError::Unsupported);
    }
    if samples.len() != w * h * ch {
        return Err(EncodeError::RasterLength);
    }

    let group_size = choose_group_size(w, h);

    // For single-group even-dimensioned 1-channel Bayer CFA tiles, 1-level Horizontal + Vertical
    // Squeeze produces 4 phase-aligned, color-decorrelated (W/2)x(H/2) bands [LL, HL, LH, HH]
    // inside standard ISO/IEC 18181-1 1-channel JXL Modular!
    if ch == 1 && cfa_bayer && w >= 4 && h >= 4 && w % 2 == 0 && h % 2 == 0 && w <= group_size && h <= group_size {
        let bands = bayer_squeeze_forward(samples, w, h);
        let bw = w / 2;
        let bh = h / 2;
        let tree = train_ma_tree(&bands, bw, bh, group_size, false);
        return Ok(encode_with_tree(
            &bands,
            w,
            h,
            1,
            bw,
            bh,
            bits_per_sample,
            RctMode::BayerSqueeze,
            &tree,
            group_size,
        ));
    }

    let rct = if ch == 1 {
        RctMode::Identity
    } else {
        // Fast subsample pre-screen selects the best RCT (YCoCg vs SubtractGreen vs Identity).
        let mut best_rct = RctMode::YCoCg;
        let mut best_score = f64::INFINITY;
        for cand in [RctMode::YCoCg, RctMode::SubtractGreen, RctMode::Identity] {
            let planes = transform_planes(samples, w, h, ch, cand);
            let score = quick_rct_score(&planes, w, h);
            if score < best_score {
                best_score = score;
                best_rct = cand;
            }
        }
        best_rct
    };

    let planes = transform_planes(samples, w, h, ch, rct);
    let tree = train_ma_tree(&planes, w, h, group_size, cfa_bayer);
    Ok(encode_with_tree(
        &planes,
        w,
        h,
        ch,
        w,
        h,
        bits_per_sample,
        rct,
        &tree,
        group_size,
    ))
}

// ============================================================================
// Self-contained decoder for 8..=16-bit 1ch/3ch lossless JXL Modular tiles
// ============================================================================

