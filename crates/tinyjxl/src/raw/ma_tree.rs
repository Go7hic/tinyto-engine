use super::*;

#[derive(Clone)]
pub(super) enum MaNode {
    Split {
        prop: u8,
        thresh: i32,
        high: usize, // val > thresh
        low: usize,  // val <= thresh
    },
    Leaf {
        pred: RawPredictor,
        ctx: usize,
    },
}

#[derive(Clone)]
pub(super) struct MaTree {
    pub(super) nodes: Vec<MaNode>,
    pub(super) num_leaves: usize,
    pub(super) uses_weighted: bool,
}

impl MaTree {
    #[inline(always)]
    pub(super) fn eval(&self, ctx: PixelCtx) -> (RawPredictor, usize) {
        let mut idx = 0usize;
        loop {
            match self.nodes[idx] {
                MaNode::Split { prop, thresh, high, low } => {
                    idx = if ctx.property(prop) > thresh { high } else { low };
                }
                MaNode::Leaf { pred, ctx } => return (pred, ctx),
            }
        }
    }

    /// Serialize the tree in ISO/IEC 18181-1 BFS order and return `(fields, bfs_tree)` where
    /// leaf context indices are renumbered `0..num_leaves` in BFS encounter order.
    pub(super) fn to_bfs_fields(&self) -> (Vec<u16>, MaTree) {
        let mut queue = VecDeque::new();
        queue.push_back(0usize);
        let mut bfs_nodes: Vec<MaNode> = Vec::with_capacity(self.nodes.len());
        let mut fields: Vec<u16> = Vec::with_capacity(self.nodes.len() * 5);
        let mut next_slot = 1usize;
        let mut leaf_id = 0usize;
        let mut uses_weighted = false;

        while let Some(orig_idx) = queue.pop_front() {
            match self.nodes[orig_idx] {
                MaNode::Split { prop, thresh, high, low } => {
                    if prop == 15 {
                        uses_weighted = true;
                    }
                    let clamped = thresh.clamp(-32767, 32767);
                    let zz = zigzag_encode(clamped) as u16;
                    fields.push(u16::from(prop) + 1);
                    fields.push(zz);
                    let h_slot = next_slot;
                    let l_slot = next_slot + 1;
                    next_slot += 2;
                    queue.push_back(high);
                    queue.push_back(low);
                    bfs_nodes.push(MaNode::Split {
                        prop,
                        thresh: clamped,
                        high: h_slot,
                        low: l_slot,
                    });
                }
                MaNode::Leaf { pred, .. } => {
                    if pred == RawPredictor::Weighted {
                        uses_weighted = true;
                    }
                    fields.push(0);
                    fields.push(pred as u16);
                    fields.push(0);
                    fields.push(0);
                    fields.push(0);
                    bfs_nodes.push(MaNode::Leaf { pred, ctx: leaf_id });
                    leaf_id += 1;
                }
            }
        }
        (
            fields,
            MaTree {
                nodes: bfs_nodes,
                num_leaves: leaf_id,
                uses_weighted,
            },
        )
    }
}

pub(super) struct TrainSample {
    pub(super) props: [i32; 10],
    pub(super) syms: [u8; 5],
    pub(super) extras: [u8; 5],
}

pub(super) fn entropy_cost_bits(counts: &[u32; TRAIN_ALPHA], total: u32, extra_bits: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let t = total as f64;
    let mut bits = t * t.log2() + extra_bits as f64;
    for &c in counts {
        if c > 1 {
            let cf = c as f64;
            bits -= cf * cf.log2();
        }
    }
    bits
}

pub(super) fn best_pred_cost(samples: &[TrainSample], indices: &[usize], num_preds: usize) -> (usize, f64) {
    let mut best_p = 0usize;
    let mut best_cost = f64::INFINITY;
    for p in 0..num_preds {
        let mut counts = [0u32; TRAIN_ALPHA];
        let mut extra = 0u64;
        for &idx in indices {
            let s = &samples[idx];
            counts[usize::from(s.syms[p]).min(TRAIN_ALPHA - 1)] += 1;
            extra += u64::from(s.extras[p]);
        }
        let cost = entropy_cost_bits(&counts, indices.len() as u32, extra);
        if cost < best_cost {
            best_cost = cost;
            best_p = p;
        }
    }
    (best_p, best_cost)
}

pub(super) fn collect_channel_samples(
    plane: &[i32],
    ch0_plane: Option<&[i32]>,
    width: usize,
    height: usize,
    group_size: usize,
    channel: usize,
    props_list: &[u8],
    preds: &[RawPredictor],
) -> Vec<TrainSample> {
    let area = width * height;
    // Odd stride guarantees all 4 Bayer phases (R, Gr, Gb, B) are sampled equally.
    let stride = ((area / MAX_TRAIN_SAMPLES_PER_CH).max(1)) | 1;
    let mut out = Vec::with_capacity((area / stride).min(MAX_TRAIN_SAMPLES_PER_CH) + 64);

    let mut global_idx = 0usize;
    for gy in (0..height).step_by(group_size) {
        let gh = group_size.min(height - gy);
        for gx in (0..width).step_by(group_size) {
            let gw = group_size.min(width - gx);
            let mut sub = vec![0i32; gw * gh];
            for r in 0..gh {
                let src = (gy + r) * width + gx;
                sub[r * gw..r * gw + gw].copy_from_slice(&plane[src..src + gw]);
            }
            let (ch0_sub, ch0_err) = if let Some(ref_plane) = ch0_plane {
                let mut rsub = vec![0i32; gw * gh];
                for r in 0..gh {
                    let src = (gy + r) * width + gx;
                    rsub[r * gw..r * gw + gw].copy_from_slice(&ref_plane[src..src + gw]);
                }
                let rerr = compute_ref_grad_residuals(&rsub, gw, gh);
                (rsub, rerr)
            } else {
                (Vec::new(), Vec::new())
            };
            let mut wp = Weighted32::new(gw);
            for r in 0..gh {
                for col in 0..gw {
                    let at = r * gw + col;
                    let cur = sub[at];
                    let (cv, ce) = if !ch0_sub.is_empty() {
                        (ch0_sub[at], ch0_err[at])
                    } else {
                        (0, 0)
                    };
                    let (pctx, est) = sample_neighbors(&sub, gw, col, r, channel, Some(&wp), cv, ce);
                    if let Some(e) = est {
                        wp.update(col, cur, &e);
                    }
                    if global_idx % stride == 0 {
                        let mut pvals = [0i32; 10];
                        for (pi, &prop) in props_list.iter().enumerate() {
                            pvals[pi] = pctx.property(prop).clamp(-32767, 32767);
                        }
                        let mut syms = [0u8; 5];
                        let mut extras = [0u8; 5];
                        for (k, &pred) in preds.iter().enumerate() {
                            let u = zigzag_encode(cur - pctx.predict(pred));
                            let (sym, _, eb) = UINT_RAW.token(u);
                            syms[k] = sym as u8;
                            extras[k] = eb;
                        }
                        out.push(TrainSample {
                            props: pvals,
                            syms,
                            extras,
                        });
                    }
                    global_idx += 1;
                }
                wp.end_row();
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
pub(super) struct LeafSplit {
    pub(super) prop: u8,
    pub(super) thresh: i32,
    pub(super) high_p: usize,
    pub(super) low_p: usize,
    pub(super) gain: f64,
    pub(super) high_cost: f64,
    pub(super) low_cost: f64,
}

pub(super) fn find_best_leaf_split(
    samples: &[TrainSample],
    indices: &[usize],
    leaf_cost: f64,
    scale: f64,
    props_list: &[u8],
    num_preds: usize,
    vals_scratch: &mut Vec<i32>,
) -> Option<LeafSplit> {
    if indices.len() < MIN_SPLIT_SAMPLES {
        return None;
    }
    let n = indices.len();
    let mut best: Option<LeafSplit> = None;

    for (pi, &prop) in props_list.iter().enumerate() {
        vals_scratch.clear();
        vals_scratch.extend(indices.iter().map(|&idx| samples[idx].props[pi]));
        vals_scratch.sort_unstable();
        if vals_scratch[0] == vals_scratch[n - 1] {
            continue;
        }

        // Up to 7 data-driven quantile thresholds (plus 0 if strictly inside range).
        let mut threshs = [0i32; 8];
        let mut nt = 0usize;
        for q in 1..=7 {
            let t = vals_scratch[n * q / 8];
            if t < vals_scratch[n - 1] && (nt == 0 || threshs[nt - 1] != t) {
                threshs[nt] = t;
                nt += 1;
            }
        }
        if vals_scratch[0] <= 0 && 0 < vals_scratch[n - 1] && !threshs[..nt].contains(&0) && nt < 8
        {
            threshs[nt] = 0;
            nt += 1;
            threshs[..nt].sort_unstable();
        }
        if nt == 0 {
            continue;
        }

        let nb = nt + 1;
        let mut bin_counts = vec![[[0u32; TRAIN_ALPHA]; 5]; nb];
        let mut bin_extras = vec![[0u64; 5]; nb];
        let mut bin_totals = vec![0u32; nb];

        for &idx in indices {
            let s = &samples[idx];
            let v = s.props[pi];
            let mut b = 0usize;
            while b < nt && v > threshs[b] {
                b += 1;
            }
            bin_totals[b] += 1;
            for p in 0..num_preds {
                bin_counts[b][p][usize::from(s.syms[p]).min(TRAIN_ALPHA - 1)] += 1;
                bin_extras[b][p] += u64::from(s.extras[p]);
            }
        }

        let mut tot_counts = [[0u32; TRAIN_ALPHA]; 5];
        let mut tot_extras = [0u64; 5];
        for b in 0..nb {
            for p in 0..num_preds {
                for sym in 0..TRAIN_ALPHA {
                    tot_counts[p][sym] += bin_counts[b][p][sym];
                }
                tot_extras[p] += bin_extras[b][p];
            }
        }

        let mut low_counts = [[0u32; TRAIN_ALPHA]; 5];
        let mut low_extras = [0u64; 5];
        let mut low_total = 0u32;
        let all_total = n as u32;

        for ti in 0..nt {
            low_total += bin_totals[ti];
            for p in 0..num_preds {
                for sym in 0..TRAIN_ALPHA {
                    low_counts[p][sym] += bin_counts[ti][p][sym];
                }
                low_extras[p] += bin_extras[ti][p];
            }
            let high_total = all_total - low_total;
            if (low_total as usize) < MIN_CHILD_SAMPLES || (high_total as usize) < MIN_CHILD_SAMPLES
            {
                continue;
            }

            let mut best_low_p = 0usize;
            let mut best_low_c = f64::INFINITY;
            let mut best_high_p = 0usize;
            let mut best_high_c = f64::INFINITY;

            for p in 0..num_preds {
                let lc = entropy_cost_bits(&low_counts[p], low_total, low_extras[p]);
                if lc < best_low_c {
                    best_low_c = lc;
                    best_low_p = p;
                }
                let mut high_c_arr = [0u32; TRAIN_ALPHA];
                for sym in 0..TRAIN_ALPHA {
                    high_c_arr[sym] = tot_counts[p][sym] - low_counts[p][sym];
                }
                let hc = entropy_cost_bits(&high_c_arr, high_total, tot_extras[p] - low_extras[p]);
                if hc < best_high_c {
                    best_high_c = hc;
                    best_high_p = p;
                }
            }

            let gain = (leaf_cost - (best_low_c + best_high_c)) * scale;
            if gain > SPLIT_OVERHEAD_BITS && best.is_none_or(|m| gain > m.gain) {
                best = Some(LeafSplit {
                    prop,
                    thresh: threshs[ti],
                    high_p: best_high_p,
                    low_p: best_low_p,
                    gain,
                    high_cost: best_high_c,
                    low_cost: best_low_c,
                });
            }
        }
    }
    best
}

pub(super) fn train_ma_tree(
    planes: &[Vec<i32>],
    width: usize,
    height: usize,
    group_size: usize,
    cfa_bayer: bool,
) -> MaTree {
    let channels = planes.len();
    let is_bayer = cfa_bayer && channels == 1;
    let ch_props: Vec<Vec<u8>> = (0..channels)
        .map(|c| {
            let mut p = if is_bayer {
                SPLIT_PROPS_BAYER.to_vec()
            } else {
                SPLIT_PROPS_SMOOTH.to_vec()
            };
            // Channels c > 0 can split on channel 0's clamped-gradient residual magnitude & sign
            // (ISO/IEC 18181-1 properties `16 + 4*(c-1) + 2` and `+3`).
            if channels > 1 && c > 0 {
                let base = 16u8 + 4u8 * ((c - 1) as u8);
                p.push(base + 2);
                p.push(base + 3);
            }
            p
        })
        .collect();
    let preds: &[RawPredictor] = if is_bayer { &PREDS_BAYER } else { &PREDS_SMOOTH };
    let num_preds = preds.len();
    let area = width * height;

    let ch_samples: Vec<Vec<TrainSample>> = (0..channels)
        .map(|c| {
            let ch0 = (channels > 1 && c > 0).then(|| planes[0].as_slice());
            collect_channel_samples(&planes[c], ch0, width, height, group_size, c, &ch_props[c], preds)
        })
        .collect();

    struct ActiveLeaf {
        node_idx: usize,
        channel: usize,
        indices: Vec<usize>,
        scale: f64,
        best_split: Option<LeafSplit>,
    }

    let mut nodes: Vec<MaNode> = Vec::with_capacity(MAX_LEAVES * 2);
    let mut active: Vec<ActiveLeaf> = Vec::with_capacity(MAX_LEAVES);
    let mut vals_scratch: Vec<i32> = Vec::new();

    if channels == 1 {
        let idxs: Vec<usize> = (0..ch_samples[0].len()).collect();
        let (bp, cost) = best_pred_cost(&ch_samples[0], &idxs, num_preds);
        let scale = area as f64 / idxs.len().max(1) as f64;
        let best_split = find_best_leaf_split(
            &ch_samples[0],
            &idxs,
            cost,
            scale,
            &ch_props[0],
            num_preds,
            &mut vals_scratch,
        );
        nodes.push(MaNode::Leaf { pred: preds[bp], ctx: 0 });
        active.push(ActiveLeaf {
            node_idx: 0,
            channel: 0,
            indices: idxs,
            scale,
            best_split,
        });
    } else if channels == 3 {
        nodes.push(MaNode::Split { prop: 0, thresh: 0, high: 1, low: 2 });
        nodes.push(MaNode::Split { prop: 0, thresh: 1, high: 3, low: 4 });
        let ch_order = [(0usize, 2usize), (2usize, 3usize), (1usize, 4usize)];
        for _ in 0..3 {
            nodes.push(MaNode::Leaf { pred: preds[0], ctx: 0 });
        }
        for (c, slot) in ch_order {
            let idxs: Vec<usize> = (0..ch_samples[c].len()).collect();
            let (bp, cost) = best_pred_cost(&ch_samples[c], &idxs, num_preds);
            let scale = area as f64 / idxs.len().max(1) as f64;
            let best_split = find_best_leaf_split(
                &ch_samples[c],
                &idxs,
                cost,
                scale,
                &ch_props[c],
                num_preds,
                &mut vals_scratch,
            );
            nodes[slot] = MaNode::Leaf { pred: preds[bp], ctx: c };
            active.push(ActiveLeaf {
                node_idx: slot,
                channel: c,
                indices: idxs,
                scale,
                best_split,
            });
        }
    } else {
        nodes.push(MaNode::Split { prop: 0, thresh: 1, high: 1, low: 2 });
        nodes.push(MaNode::Split { prop: 0, thresh: 2, high: 3, low: 4 });
        nodes.push(MaNode::Split { prop: 0, thresh: 0, high: 5, low: 6 });
        for _ in 0..4 {
            nodes.push(MaNode::Leaf { pred: preds[0], ctx: 0 });
        }
        for (c, slot) in [(3usize, 3usize), (2, 4), (1, 5), (0, 6)] {
            let idxs: Vec<usize> = (0..ch_samples[c].len()).collect();
            let (bp, cost) = best_pred_cost(&ch_samples[c], &idxs, num_preds);
            let scale = area as f64 / idxs.len().max(1) as f64;
            let best_split = find_best_leaf_split(
                &ch_samples[c],
                &idxs,
                cost,
                scale,
                &ch_props[c],
                num_preds,
                &mut vals_scratch,
            );
            nodes[slot] = MaNode::Leaf { pred: preds[bp], ctx: c };
            active.push(ActiveLeaf {
                node_idx: slot,
                channel: c,
                indices: idxs,
                scale,
                best_split,
            });
        }
    }

    // Greedy best-first splitting up to MAX_LEAVES total leaves (only rescoring new children).
    while active.len() < MAX_LEAVES {
        let mut best_pos: Option<usize> = None;
        let mut best_gain = 0.0f64;
        for (leaf_pos, leaf) in active.iter().enumerate() {
            if let Some(sp) = leaf.best_split {
                if sp.gain > best_gain {
                    best_gain = sp.gain;
                    best_pos = Some(leaf_pos);
                }
            }
        }
        let Some(leaf_pos) = best_pos else {
            break;
        };

        let leaf = active.swap_remove(leaf_pos);
        let sp = leaf.best_split.unwrap();
        let props_list = &ch_props[leaf.channel];
        let pi = props_list.iter().position(|&x| x == sp.prop).unwrap();
        let samples = &ch_samples[leaf.channel];
        let mut high_idxs = Vec::with_capacity(leaf.indices.len() / 2);
        let mut low_idxs = Vec::with_capacity(leaf.indices.len() / 2);
        for idx in leaf.indices {
            if samples[idx].props[pi] > sp.thresh {
                high_idxs.push(idx);
            } else {
                low_idxs.push(idx);
            }
        }

        let high_slot = nodes.len();
        let low_slot = high_slot + 1;
        nodes.push(MaNode::Leaf { pred: preds[sp.high_p], ctx: 0 });
        nodes.push(MaNode::Leaf { pred: preds[sp.low_p], ctx: 0 });
        nodes[leaf.node_idx] = MaNode::Split {
            prop: sp.prop,
            thresh: sp.thresh,
            high: high_slot,
            low: low_slot,
        };
        let high_split = find_best_leaf_split(
            samples,
            &high_idxs,
            sp.high_cost,
            leaf.scale,
            props_list,
            num_preds,
            &mut vals_scratch,
        );
        let low_split = find_best_leaf_split(
            samples,
            &low_idxs,
            sp.low_cost,
            leaf.scale,
            props_list,
            num_preds,
            &mut vals_scratch,
        );
        active.push(ActiveLeaf {
            node_idx: high_slot,
            channel: leaf.channel,
            indices: high_idxs,
            scale: leaf.scale,
            best_split: high_split,
        });
        active.push(ActiveLeaf {
            node_idx: low_slot,
            channel: leaf.channel,
            indices: low_idxs,
            scale: leaf.scale,
            best_split: low_split,
        });
    }

    let uses_weighted = nodes.iter().any(|n| match *n {
        MaNode::Leaf { pred, .. } => pred == RawPredictor::Weighted,
        MaNode::Split { prop, .. } => prop == 15,
    });
    MaTree {
        nodes,
        num_leaves: active.len(),
        uses_weighted,
    }
}

// ============================================================================
// 32-bit Lossless 1-level Horizontal + Vertical Squeeze for 1ch Bayer CFA
// ============================================================================

