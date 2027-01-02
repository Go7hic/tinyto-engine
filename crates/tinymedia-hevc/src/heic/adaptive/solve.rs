use super::*;

impl Tree {
    pub(super) fn mark_edges(
        &self,
        edges: &mut DeblockEdges,
        x: usize,
        y: usize,
        side: usize,
        qp: &mut u8,
        coded_qp: u8,
        bidirectional:bool,
    ) {
        match self {
            Self::Leaf(unit) => {
                // The group QP delta takes effect at its first CU with residuals.
                if *qp != coded_qp && (0..3).any(|component| unit.transform.coded(component)) {
                    *qp = coded_qp;
                }
                edges.quantizer(x, y, side, *qp);
                edges.record_prediction(x, y, side, None, false, false);
                unit.transform.mark_edges(edges, x, y, side);
            }
            Self::Split(children) => {
                let half = side / 2;
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children) {
                    if let Some(child) = child {
                        child.mark_edges(edges, x + dx * half, y + dy * half, half, qp, coded_qp,bidirectional);
                    }
                }
            }
            Self::Copy(shift) => {
                debug_assert_eq!(*shift, 0);
                edges.quantizer(x, y, side, *qp);
                edges.mark(x, y, side);
                edges.record_prediction(x, y, side, Some(Vector::ZERO), false, false);
                if bidirectional { edges.record_b(x, y, side, BMotion::COLOCATED); }
            }
            Self::Temporal(unit) => {
                if unit.coded() {
                    *qp = coded_qp;
                }
                edges.quantizer(x, y, side, *qp);
                if let Some(rectangles) = unit.b_rectangles.as_deref() {
                    edges.record_rectangles([x, y], side, *rectangles, bidirectional);
                    if let Some(TransformTree::Split { children, .. }) = unit.transform.as_deref() {
                        let half = side / 2;
                        for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                            edges.record_transform_luma([x + dx * half, y + dy * half], half, child.coded(0));
                        }
                    } else if unit.transform.is_none() && unit.blocks[0].coded() {
                        edges.record_transform_luma([x, y], side, true);
                    }
                } else if let Some(split) = &unit.partition {
                    debug_assert_eq!(side, MIN_CU);
                    const HALF: usize = MIN_CU / 2;
                    for (i, (dx, dy)) in CHILDREN.into_iter().enumerate() {
                        let [x, y] = [x + dx * HALF, y + dy * HALF];
                        edges.mark(x, y, HALF);
                        let vector = if bidirectional { unit.vector } else { split.vectors[dy] };
                        edges.record_prediction(
                            x,
                            y,
                            HALF,
                            Some(vector),
                            split.luma[i].coded(),
                            unit.older,
                        );
                        if bidirectional {
                            edges.record_b(x, y, HALF, unit.b_motion());
                        }
                    }
                } else if let Some(tree) = unit.transform.as_deref() {
                    tree.mark_inter_edges(edges, x, y, side, unit, bidirectional);
                } else {
                    edges.mark(x, y, side);
                    edges.record_prediction(x, y, side, Some(unit.vector), unit.blocks[0].coded(), unit.older);
                    if bidirectional { edges.record_b(x, y, side, unit.b_motion()); }
                }
            }
        }
    }

    pub(super) fn cost(&self) -> i64 {
        match self {
            Self::Leaf(unit) => unit.cost,
            Self::Temporal(unit) => unit.cost,
            Self::Copy(_) => 0,
            Self::Split(children) => children.iter().flatten().map(|child| child.cost()).sum(),
        }
    }

    pub(super) fn has_temporal(&self) -> bool {
        match self {
            Self::Temporal(_) => true,
            Self::Split(children) => children.iter().flatten().any(|child| child.has_temporal()),
            _ => false,
        }
    }
}

pub(super) fn search_intra_part(
    refs: &References,
    source: [[i32; 4]; 4],
    whole: u8,
    predicted: [u8; 3],
    q: Quantization,
    depth: u8,
    options: AdaptiveOptions,
) -> (IntraMode, SolvedBlock<4>) {
    let eval_count = if options.still_full_satd { 4 } else { 2 };
    let mut top = [(i64::MAX, 35u8, [[0; 4]; 4]); 4];
    if refs.is_constant() {
        let mut sorted = predicted;
        sorted.sort_unstable();
        let value = refs.prediction(sorted[0], true, depth).sample(0, 0);
        for i in 0..eval_count {
            top[i] = (0, sorted[i.min(2)], [[value; 4]; 4]);
        }
    } else {
        // Cover the full angular range sparsely, then check the top
        // neighborhoods. Only the winners get a full residual trial.
        let mut mask = [0u8, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34]
            .into_iter()
            .chain(predicted)
            .chain([whole])
            .fold(0u64, |mask, mode| mask | (1 << mode));
        let mut visited = 0u64;
        for refine in [true, false] {
            while mask != 0 {
                let mode = mask.trailing_zeros() as u8;
                mask &= mask - 1;
                visited |= 1 << mode;
                let prediction = refs.prediction(mode, true, depth).block::<4>();
                let residual = std::array::from_fn(|i| {
                    std::array::from_fn(|j| source[i][j] - prediction[i][j])
                });
                let score =
                    transform::hadamard_cost(residual) + i64::from(!predicted.contains(&mode)) * 8;
                let trial = (score, mode, prediction);
                if let Some(at) = top[..eval_count].iter().position(|e| (score, mode) < (e.0, e.1)) {
                    for j in (at + 1..eval_count).rev() {
                        top[j] = top[j - 1];
                    }
                    top[at] = trial;
                }
            }
            if refine {
                for &(_, mode, _) in &top[..eval_count] {
                    if (2..=34).contains(&mode) {
                        for candidate in mode.saturating_sub(2).max(2)..=(mode + 2).min(34) {
                            mask |= 1 << candidate;
                        }
                    }
                }
                mask &= !visited;
            }
        }
    }
    let solve = |value, prediction| {
        let mode = IntraMode { value, predicted };
        let mut block = solve_prediction(
            &source,
            &prediction,
            Scan::for_mode(4, true, value),
            Kind::Dst,
            depth,
            options,
            q.scale[0],
            q.lambda,
            Coefficients::N4,
        );
        block.cost += q.lambda * mode.bits();
        (mode, block)
    };
    if eval_count == 2 {
        let [(_, first, a), (_, second, b), ..] = top;
        if a == b && Scan::for_mode(4, true, first) == Scan::for_mode(4, true, second) {
            // Identical samples and scan order give the same residual.
            let bits = |value| IntraMode { value, predicted }.bits();
            if bits(second) < bits(first) {
                return solve(second, b);
            }
            return solve(first, a);
        }
        let first = solve(first, a);
        let second = solve(second, b);
        if second.1.cost < first.1.cost {
            return second;
        }
        return first;
    }
    let mut best: Option<(IntraMode, SolvedBlock<4>)> = None;
    let mut tried = 0u64;
    for &(_, mode, prediction) in &top[..eval_count] {
        if mode >= 35 || tried & (1 << mode) != 0 {
            continue;
        }
        tried |= 1 << mode;
        let cand = solve(mode, prediction);
        if best.as_ref().is_none_or(|b| cand.1.cost < b.1.cost) {
            best = Some(cand);
        }
    }
    best.unwrap()
}

pub(super) fn solve_block<const N: usize, T: Copy + Into<i32>>(
    plane: &mut Plane<'_, T>,
    refs: &References,
    [x, y]: [usize; 2],
    mode: u8,
    luma: bool,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> (i64, i64, Block) {
    let prediction = refs.prediction(mode, luma, depth);
    let source = plane.source_block::<N>(x, y);
    let predicted = prediction.block::<N>();
    let mut options = options;
    if !luma && options.residual_trial.anchor {
        options.residual_trial=residual_trial(false);
    }
    options.residual_trial.ac = if luma { options.residual_trial.intra_ac } else { 0 };
    options.scaling = options.video_scaling.list(true, !luma);
    options.residual_rate = options.residual_rate.map(|rate| rate.for_plane(!luma));
    let intra = options.intra_residual;
    if let Some(rate) = &mut options.residual_rate {
        rate.chroma_intra = !luma;
        rate.early_zero = None;
        rate.suffix_rate_percent = intra.map_or(0, |policy| policy.trim);
        rate.shrink_rate_percent = intra.map_or(0, |policy| policy.shrink);
        rate.chroma_pruning = intra.is_some();
        rate.group_refinement = None;
        rate.group_search = intra
            .and_then(|policy| policy.group_strength.map(|strength| {
                ResidualGroupPolicy { min_side: policy.minimum_side.max(8), planes: 3, strength }
            }))
            .or_else(|| (options.still_trellis_strength > 0).then_some(ResidualGroupPolicy {
                min_side: if options.still_trellis_all_scans { 4 } else { 8 },
                planes: 3,
                strength: options.still_trellis_strength,
            }));
        rate.low_frequency_trial = None;
    }
    if let Some(policy) = intra {
        options.residual_trial.guard = policy.guard;
        if options.residual_trial.span == 0 {
            options.residual_trial.span = 8;
        }
        options.residual_trial.min_size = 0;
        options.residual_trial.max_size = 32;
    }
    let residual_lambda = intra.map_or(lambda, |policy| lambda * policy.weight / 100);
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let solved = solve_prediction_into(
        &source,
        &predicted,
        Scan::for_mode(N, luma, mode),
        if N == 4 && luma { Kind::Dst } else { Kind::Dct },
        depth,
        options,
        scale,
        residual_lambda,
        wrap,
        &mut recon,
    );
    // SAFETY: solve_prediction_into initialized all elements of recon.
    plane.set_block(x, y, unsafe { recon.assume_init_ref() });
    // Use the original rate weight when ranking prediction modes and partitions.
    let cost = if residual_lambda == lambda {
        solved.cost
    } else {
        solved.distortion + (solved.cost - solved.distortion) * lambda / residual_lambda
    };
    (cost, solved.distortion, solved.block)
}

pub(super) fn solve_temporal<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    prediction: TemporalPrediction,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> Option<(i64, i64, Block, Vec<u8>)> {
    let mut predicted_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    temporal_pixels_into::<N, _>(plane, reference, [x, y], prediction, &mut predicted_buf);
    let mut source_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    plane.source_block_into::<N>(x, y, &mut source_buf);
    let mut recon_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    // SAFETY: temporal_pixels_into and source_block_into initialized both buffers.
    let solved = solve_temporal_prediction_into(
        unsafe { source_buf.assume_init_ref() },
        unsafe { predicted_buf.assume_init_ref() },
        options,
        scale,
        lambda,
        ceiling,
        wrap,
        &mut recon_buf,
    )?;
    // SAFETY: solve_temporal_prediction_into initialized recon_buf before returning Some.
    Some((
        solved.cost,
        solved.distortion,
        solved.block,
        b_reconstruction_samples(unsafe { recon_buf.assume_init_ref() }),
    ))
}
pub(super) fn solve_temporal_block<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    prediction: TemporalPrediction,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> SolvedBlock<N> {
    solve_temporal_block_bounded(plane, reference, [x, y], prediction, options, scale, lambda, i64::MAX, wrap)
        .expect("unbounded temporal transform")
}

pub(super) fn solve_temporal_block_bounded<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>,
    reference: &[u8],
    [x, y]: [usize; 2],
    prediction: TemporalPrediction,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> Option<SolvedBlock<N>> {
    let mut predicted_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    temporal_pixels_into::<N, _>(plane, reference, [x, y], prediction, &mut predicted_buf);
    let mut source_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    plane.source_block_into::<N>(x, y, &mut source_buf);
    // SAFETY: temporal_pixels_into and source_block_into initialized both buffers.
    solve_temporal_prediction_bounded(
        unsafe { source_buf.assume_init_ref() },
        unsafe { predicted_buf.assume_init_ref() },
        options, scale, lambda, ceiling, wrap,
    )
}

#[inline]
pub(super) fn temporal_pixels_into<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>, reference: &[u8], [x, y]: [usize; 2], prediction: TemporalPrediction,
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) {
    let dst = out.as_mut_ptr().cast::<[i32; N]>();
    match prediction {
        TemporalPrediction::CoLocated => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if N >= 8 && N.is_multiple_of(8) {
                use std::arch::aarch64::*;
                assert!(N > 0 && (y + N - 1) * plane.stride + x + N <= reference.len());
                let src_base = reference.as_ptr();
                // SAFETY: asserted bounds cover all N rows of N bytes; dst holds N rows of N i32s.
                unsafe {
                    for dy in 0..N {
                        let srow = src_base.add((y + dy) * plane.stride + x);
                        let drow = dst.add(dy).cast::<i32>();
                        for dx in (0..N).step_by(8) {
                            let w16 = vmovl_u8(vld1_u8(srow.add(dx)));
                            vst1q_s32(drow.add(dx), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(w16))));
                            vst1q_s32(drow.add(dx + 4), vreinterpretq_s32_u32(vmovl_high_u16(w16)));
                        }
                    }
                }
                return;
            }
            for dy in 0..N {
                let at = (y + dy) * plane.stride + x;
                let src = &reference[at..at + N];
                let drow = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    unsafe { drow.add(dx).write(i32::from(src[dx])) };
                }
            }
        }
        TemporalPrediction::Filtered(filter) => {
            // Shifting the full filter sum by six before adding 32 matches
            // Interpolation::predict bit-for-bit without an intermediate copy.
            filter.predict_internal_into(reference, plane.stride, out);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if N.is_multiple_of(4) {
                use std::arch::aarch64::*;
                let ptr = out.as_mut_ptr().cast::<i32>();
                let len = N * N;
                // SAFETY: predict_internal_into initialized all N*N elements, and 16 | N*N when 4 | N.
                unsafe {
                    let zero = vdupq_n_s32(0);
                    let max255 = vdupq_n_s32(255);
                    let round = vdupq_n_s32(32);
                    for i in (0..len).step_by(16) {
                        let s0 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i)), round));
                        let s1 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i + 4)), round));
                        let s2 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i + 8)), round));
                        let s3 = vshrq_n_s32::<6>(vaddq_s32(vld1q_s32(ptr.add(i + 12)), round));
                        vst1q_s32(ptr.add(i), vminq_s32(vmaxq_s32(s0, zero), max255));
                        vst1q_s32(ptr.add(i + 4), vminq_s32(vmaxq_s32(s1, zero), max255));
                        vst1q_s32(ptr.add(i + 8), vminq_s32(vmaxq_s32(s2, zero), max255));
                        vst1q_s32(ptr.add(i + 12), vminq_s32(vmaxq_s32(s3, zero), max255));
                    }
                }
                return;
            }
            // SAFETY: predict_internal_into initialized all elements of out.
            for sample in unsafe { out.assume_init_mut() }.as_flattened_mut() {
                *sample = ((*sample + 32) >> 6).clamp(0, 255);
            }
        }
        TemporalPrediction::ExtendedVertical(shift) => {
            for dy in 0..N {
                let row = reference_row(y + dy, shift, plane.rows);
                let at = row * plane.stride + x;
                let src = &reference[at..at + N];
                let drow = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    unsafe { drow.add(dx).write(i32::from(src[dx])) };
                }
            }
        }
        TemporalPrediction::ExtendedInteger([vx, vy]) => {
            for dy in 0..N {
                let py = (y + dy)
                    .saturating_add_signed(isize::from(vy))
                    .min(plane.rows - 1);
                let drow = unsafe { dst.add(dy).cast::<i32>() };
                for dx in 0..N {
                    let px = (x + dx)
                        .saturating_add_signed(isize::from(vx))
                        .min(plane.stride - 1);
                    unsafe { drow.add(dx).write(i32::from(reference[py * plane.stride + px])) };
                }
            }
        }
    }
}

pub(super) fn solve_temporal_prediction_bounded<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> Option<SolvedBlock<N>> {
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let meta = solve_temporal_prediction_into(source, predicted, options, scale, lambda, ceiling, wrap, &mut recon)?;
    // SAFETY: solve_temporal_prediction_into initialized recon before returning Some.
    Some(meta.into_block(unsafe { recon.assume_init() }))
}

pub(super) fn solve_temporal_prediction_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    ceiling: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    let search_limit = if options.residual_trial.zero_plane != 0
        || options.residual_rate.is_some_and(|rate| rate.zero.is_some())
    {
        i64::MAX
    } else {
        ceiling
    };
    let solved = solve_inter_coefficients_into(
        source, predicted, Scan::Diagonal, Kind::Dct, 8, options, scale, lambda, wrap,
        search_limit, None, i64::MAX, out_reconstructed,
    )?;
    if options.residual_trial.zero_plane != 0 && solved.block.coded() {
        let [luma, chroma_sse, structure] = p_zero_limits();
        let chroma = options.residual_trial.zero_plane == 2;
        let allowance = if chroma { chroma_sse } else { luma };
        if allowance != 0 {
            // SAFETY: solve_inter_coefficients_into initialized out_reconstructed.
            let coded_reconstructed = unsafe { out_reconstructed.assume_init_ref() };
            if let Some((zero_cost, zero_distortion)) = consider_zero_residual_check(
                source, predicted, solved.cost, solved.distortion, coded_reconstructed, lambda,
                allowance, (!chroma).then_some(structure),
                local_omission_milli().filter(|_| !chroma),
            ) {
                if zero_cost < ceiling {
                    out_reconstructed.write(*predicted);
                    return Some(SolvedMeta {
                        cost: zero_cost,
                        distortion: zero_distortion,
                        block: Block { coefficients: None, scan: Scan::Diagonal, skip: false },
                    });
                }
                return None;
            }
        }
    }
    (solved.cost < ceiling).then_some(solved)
}

// A slot is private to a picture, component and transform size. The source,
// scaling lists and base coding policy are fixed for that scope. The origin,
// local quantizer, omission settings and *all* predicted pixels must match.
#[derive(Default)]
pub(super) struct InterReconstructions {
    pub(super) sizes: std::cell::RefCell<[Vec<InterReconstruction>; 4]>,
}

#[derive(Default)]
pub(super) struct InterReconstruction {
    pub(super) origin: [usize; 2],
    pub(super) scale: i32,
    pub(super) lambda: i64,
    pub(super) zero_plane: u8,
    pub(super) zero: Option<ZeroResidual>,
    pub(super) compound: bool,
    pub(super) samples: Vec<i32>,
    pub(super) coded: bool,
    pub(super) skip: bool,
    pub(super) cost: i64,
    pub(super) distortion: i64,
}

impl InterReconstructions {
    pub(super) fn solve<const N: usize>(
        &self, component: usize, origin: [usize; 2], prediction: &[[i32; N]; N],
        q: Quantization, options: &AdaptiveOptions, compound: bool,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
        solve: impl FnOnce() -> Option<SolvedBlock<N>>,
    ) -> Option<SolvedBlock<N>> {
        let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let meta = self.solve_into(component, origin, prediction, q, options, compound, wrap, &mut recon, |out| {
            let block = solve()?;
            out.write(block.reconstructed);
            Some(SolvedMeta { cost: block.cost, distortion: block.distortion, block: block.block })
        })?;
        // SAFETY: solve_into initialized recon before returning Some.
        Some(meta.into_block(unsafe { recon.assume_init() }))
    }

    pub(super) fn solve_into<const N: usize>(
        &self, component: usize, origin: [usize; 2], prediction: &[[i32; N]; N],
        q: Quantization, options: &AdaptiveOptions, compound: bool,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
        out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
        solve: impl FnOnce(&mut std::mem::MaybeUninit<[[i32; N]; N]>) -> Option<SolvedMeta>,
    ) -> Option<SolvedMeta> {
        // A live arithmetic state or a group search can change the winner
        // between identical predictions. Keep diagnostic counts intact too.
        let Some(rate) = options.residual_rate.filter(|r| r.live_mix == 0 && !r.cache.report
            && r.group_search.is_none() && r.chroma_rd.is_none()) else {
            return solve(out_reconstructed);
        };
        let mut sizes = self.sizes.borrow_mut();
        let entries = &mut sizes[N.ilog2() as usize - 2];
        // A split visits four children. Use the low position bits only to
        // select a slot, never to establish equality.
        let quadrant = (origin[0] / N & 1) + 2 * (origin[1] / N & 1);
        if entries.is_empty() {
            entries.resize_with(3 * 4, InterReconstruction::default);
        }
        let slot = &mut entries[component * 4 + quadrant];
        let scale = q.scale[component];
        let zero_plane = options.residual_trial.zero_plane;
        let n = N * N;
        if slot.origin == origin && slot.scale == scale && slot.lambda == q.lambda
            && slot.compound == compound && slot.zero == rate.zero && slot.zero_plane == zero_plane
            && !slot.samples.is_empty() && slot.samples[..n] == *prediction.as_flattened()
        {
            // SAFETY: slot.samples has length 3*n; copy n reconstructed i32s directly into out_reconstructed.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    slot.samples.as_ptr().add(n),
                    out_reconstructed.as_mut_ptr().cast::<i32>(),
                    n,
                );
            }
            let coefficients = slot.coded.then(|| {
                // SAFETY: slot.samples[2*n..3*n] holds n initialized i32 coefficient levels.
                wrap(unsafe { CoeffBuf::from_slice_ptr(slot.samples.as_ptr().add(2 * n)) })
            });
            return Some(SolvedMeta {
                cost: slot.cost, distortion: slot.distortion,
                block: Block { coefficients, scan: Scan::Diagonal, skip: slot.skip },
            });
        }
        let solved = solve(out_reconstructed)?;
        if slot.samples.is_empty() {
            slot.samples.resize(3 * n, 0);
        }
        slot.origin = origin;
        slot.scale = scale;
        slot.lambda = q.lambda;
        slot.zero_plane = zero_plane;
        slot.zero = rate.zero;
        slot.compound = compound;
        slot.skip = solved.block.skip;
        slot.coded = solved.block.coded();
        slot.cost = solved.cost;
        slot.distortion = solved.distortion;
        slot.samples[..n].copy_from_slice(prediction.as_flattened());
        // SAFETY: solve initialized all elements of out_reconstructed before returning Some.
        slot.samples[n..2 * n].copy_from_slice(unsafe { out_reconstructed.assume_init_ref() }.as_flattened());
        if let Some(levels) = &solved.block.coefficients {
            slot.samples[2 * n..].copy_from_slice(match levels {
                Coefficients::N4(c) => c.as_flattened(),
                Coefficients::N8(c) => c.as_flattened(),
                Coefficients::N16(c) => c.as_flattened(),
                Coefficients::N32(c) => c.as_flattened(),
            });
        }
        Some(solved)
    }
}

#[cfg(test)]
#[test]
fn cabac_syntax_bits_always_exceed_quarter_active_lower_bound() {
    use crate::preset::{enter_tuning_scope, TuningTable};
    let tuning = TuningTable::from_map([("R120_RESIDUAL_RATE".into(), "100,15".into())].into());
    let _scope = enter_tuning_scope(Some(tuning));
    pub(super) fn check<const N: usize>(levels: &[[i32; N]; N]) {
        let stats = coefficient_stats(levels);
        let active = stats.bits;
        let floor = active >> 2;
        for qp in [0u8, 12, 24, 36, 51] {
            for role in [1u8, 2, 4, 8] {
                let rate = residual_rate(role, qp, 0, None).unwrap();
                for chroma in [false, true] {
                    let r = rate.for_plane(chroma);
                    let bits = r.bits(levels, Scan::Diagonal, None, true, active, stats, false);
                    assert!(
                        bits >= floor,
                        "N={N} qp={qp} role={role} chroma={chroma} bits={bits} < floor={floor} (active={active})"
                    );
                }
            }
        }
    }
    // Worst-case dense 1s, dense 2s, sparse single coeff, and high magnitudes.
    check(&[[1i32; 4]; 4]);
    check(&[[2i32; 4]; 4]);
    check(&[[1i32; 8]; 8]);
    check(&[[1i32; 16]; 16]);
    check(&[[2i32; 16]; 16]);
    check(&[[1i32; 32]; 32]);
    let mut sparse = [[0i32; 16]; 16];
    sparse[0][0] = 1;
    check(&sparse);
    sparse[15][15] = -513;
    check(&sparse);
}

#[cfg(test)]
#[test]
fn inter_reconstruction_is_scoped_to_the_exact_prediction_and_policy() {
    use crate::preset::{enter_tuning_scope, TuningTable};
    let tuning = TuningTable::from_map([("R120_RESIDUAL_RATE".into(), "100,15".into())].into());
    let _scope = enter_tuning_scope(Some(tuning));
    let cache = InterReconstructions::default();
    let mut options = AdaptiveOptions { residual_rate: residual_rate(4, 26, 0, None), ..Default::default() };
    let mut rate = options.residual_rate.unwrap();
    rate.live_mix = 0;
    rate.cache.report = false;
    rate.chroma_rd = None;
    rate.group_search = None;
    options.residual_rate = Some(rate);
    let q = Quantization::new(26, 8, options.picture);
    let initial = [[53; 4]; 4];
    let mut other = initial;
    other[3][2] += 1;
    let key = |p: &[[i32; 4]; 4], c, xy, q, options: &AdaptiveOptions, compound, hit: bool| {
        let mut calculated = false;
        let value = cache.solve(c, xy, p, q, options, compound, Coefficients::N4, || {
            calculated = true;
            Some(SolvedBlock {
                cost: 199, distortion: 12, reconstructed: *p,
                block: Block {
                    coefficients: (p == &initial).then(|| Coefficients::N4(CoeffBuf::new([[-2; 4]; 4]))),
                    scan: Scan::Diagonal, skip: p == &initial,
                },
            })
        }).unwrap();
        assert_eq!(calculated, !hit);
        assert_eq!((value.cost, value.distortion, value.reconstructed), (199, 12, *p));
        assert_eq!(value.block.skip, p == &initial);
        assert!(value.block.scan == Scan::Diagonal);
        match value.block.coefficients {
            Some(Coefficients::N4(levels)) if p == &initial => assert_eq!(*levels, [[-2; 4]; 4]),
            None if p != &initial => {}
            _ => panic!("unexpected cached coefficients"),
        }
    };
    key(&initial, 0, [0, 0], q, &options, false, false);
    key(&initial, 0, [0, 0], q, &options, false, true);
    key(&other, 0, [0, 0], q, &options, false, false);
    key(&other, 0, [0, 0], q, &options, false, true);
    key(&other, 0, [8, 0], q, &options, false, false);
    key(&other, 1, [8, 0], q, &options, false, false);
    key(&other, 1, [8, 0], q, &options, true, false);
    let q = Quantization { lambda: q.lambda + 1, ..q };
    key(&other, 1, [8, 0], q, &options, true, false);
    let q = Quantization { scale: q.scale.map(|v| v + 1), ..q };
    key(&other, 1, [8, 0], q, &options, true, false);
    options.residual_trial.zero_plane = 2;
    key(&other, 1, [8, 0], q, &options, true, false);
    key(&other, 1, [8, 0], q, &options, true, true);
    options.residual_rate.as_mut().unwrap().live_mix = 100;
    key(&other, 1, [8, 0], q, &options, true, false);
}

pub(super) struct SolvedBlock<const N: usize> {
    pub(super) cost: i64,
    pub(super) distortion: i64,
    pub(super) block: Block,
    pub(super) reconstructed: [[i32; N]; N],
}

pub(super) struct SolvedMeta {
    pub(super) cost: i64,
    pub(super) distortion: i64,
    pub(super) block: Block,
}

impl SolvedMeta {
    #[inline(always)]
    pub(super) fn into_block<const N: usize>(self, reconstructed: [[i32; N]; N]) -> SolvedBlock<N> {
        SolvedBlock {
            cost: self.cost,
            distortion: self.distortion,
            block: self.block,
            reconstructed,
        }
    }
}

#[inline]
pub(super) fn b_reconstruction_samples<const N: usize>(pixels: &[[i32; N]; N]) -> Vec<u8> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N >= 4 && N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        let len = N * N;
        let mut out = Vec::<u8>::with_capacity(len);
        let src = pixels.as_ptr().cast::<i32>();
        let dst = out.as_mut_ptr();
        // SAFETY: `N >= 4 && 4 | N` implies `16 | N * N`; every byte of `out` is
        // written before `set_len(len)`. Narrowing keeps the exact low 8 bits (`as u8`).
        unsafe {
            for i in (0..len).step_by(16) {
                let a = vmovn_s32(vld1q_s32(src.add(i)));
                let b = vmovn_s32(vld1q_s32(src.add(i + 4)));
                let c = vmovn_s32(vld1q_s32(src.add(i + 8)));
                let d = vmovn_s32(vld1q_s32(src.add(i + 12)));
                let ab = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(a, b)));
                let cd = vmovn_u16(vreinterpretq_u16_s16(vcombine_s16(c, d)));
                vst1q_u8(dst.add(i), vcombine_u8(ab, cd));
            }
            out.set_len(len);
        }
        return out;
    }
    pixels.as_flattened().iter().map(|&sample| sample as u8).collect()
}

pub(super) fn solve_prediction<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
) -> SolvedBlock<N> {
    solve_prediction_bounded(source, predicted, scan, default_kind, depth, options, scale, lambda, wrap, i64::MAX)
        .expect("unbounded prediction")
}

pub(super) fn solve_prediction_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> SolvedMeta {
    solve_prepared_prediction_into(source, predicted, scan, default_kind, depth, options, scale, lambda,
        wrap, i64::MAX, None, i64::MAX, out_reconstructed)
        .expect("unbounded prediction")
}

// Keep presence information local to the final, post-sign-hiding levels.
// A variant that changes even one level must be measured independently.
#[derive(Clone, Copy)]
pub(super) struct CoefficientStats {
    pub(super) bits: i64,
    pub(super) groups: Option<std::num::NonZeroU64>,
}

#[inline]
pub(super) fn coefficient_stats<const N: usize>(levels: &[[i32; N]; N]) -> CoefficientStats {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r177_coefficient_bits, r286_group_bitmap))]
    if matches!(N, 16 | 32) {
        use std::arch::aarch64::*;
        // SAFETY: N is a multiple of four. Each load spans one full 4x4
        // group row. The largest possible sum is 32 * 32 * 34.
        unsafe {
            let score = |v| {
                let mag = vreinterpretq_u32_s32(vabsq_s32(v));
                vbicq_u32(vsubq_u32(vdupq_n_u32(34), vclzq_u32(mag)), vceqzq_u32(mag))
            };
            let mut total = vdupq_n_u32(0);
            let mut groups = 0u64;
            for (gy, rows) in levels.as_chunks::<4>().0.iter().enumerate() {
                let mut mask = 0u64;
                for gx in 0..N / 4 {
                    let load = |i: usize| vld1q_s32(rows[i].as_ptr().add(4 * gx));
                    let (a, b, c, d) = (load(0), load(1), load(2), load(3));
                    let any = vorrq_s32(vorrq_s32(a, b), vorrq_s32(c, d));
                    if vmaxvq_u32(vreinterpretq_u32_s32(any)) == 0 { continue; }
                    mask |= 1 << gx;
                    let ab = vaddq_u32(score(a), score(b));
                    let cd = vaddq_u32(score(c), score(d));
                    total = vaddq_u32(total, vaddq_u32(ab, cd));
                }
                groups |= mask << (gy * (N / 4));
            }
            return CoefficientStats {
                bits: i64::from(vaddvq_u32(total)),
                groups: std::num::NonZeroU64::new(groups),
            };
        }
    }
    CoefficientStats { bits: approximate_coefficient_bits(levels), groups: None }
}

#[inline]
pub(super) fn approximate_coefficient_bits<const N: usize>(levels: &[[i32; N]; N]) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r177_coefficient_bits))]
    if N >= 4 && N.is_multiple_of(4) {
        use std::arch::aarch64::*;

        // SAFETY: every row holds N i32 values (N is a multiple of 4).
        // Reinterpreting the signed absolute value preserves the magnitude of i32::MIN as well.
        return unsafe {
            let base = vdupq_n_u32(34);
            let score4 = |v: int32x4_t| -> uint32x4_t {
                // SAFETY: NEON target feature is enabled by cfg.
                unsafe {
                    let magnitude = vreinterpretq_u32_s32(vabsq_s32(v));
                    let weight = vsubq_u32(base, vclzq_u32(magnitude));
                    vbicq_u32(weight, vceqzq_u32(magnitude))
                }
            };
            if N >= 16 && N.is_multiple_of(16) {
                let mut t0 = vdupq_n_u32(0);
                let mut t1 = t0;
                let mut t2 = t0;
                let mut t3 = t0;
                for row in levels {
                    let ptr = row.as_ptr();
                    for x in (0..N).step_by(16) {
                        let c0 = vld1q_s32(ptr.add(x));
                        let c1 = vld1q_s32(ptr.add(x + 4));
                        let c2 = vld1q_s32(ptr.add(x + 8));
                        let c3 = vld1q_s32(ptr.add(x + 12));
                        let any = vorrq_s32(vorrq_s32(c0, c1), vorrq_s32(c2, c3));
                        if vmaxvq_u32(vreinterpretq_u32_s32(any)) == 0 {
                            continue;
                        }
                        t0 = vaddq_u32(t0, score4(c0));
                        t1 = vaddq_u32(t1, score4(c1));
                        t2 = vaddq_u32(t2, score4(c2));
                        t3 = vaddq_u32(t3, score4(c3));
                    }
                }
                return i64::from(vaddvq_u32(vaddq_u32(vaddq_u32(t0, t1), vaddq_u32(t2, t3))));
            }
            let (chunks, remainder) = levels.as_flattened().as_chunks::<4>();
            debug_assert!(remainder.is_empty());
            let mut total = vdupq_n_u32(0);
            for chunk in chunks {
                total = vaddq_u32(total, score4(vld1q_s32(chunk.as_ptr())));
            }
            i64::from(vaddvq_u32(total))
        };
    }
    levels.iter().flatten().filter_map(|level| level.unsigned_abs().checked_ilog2())
        .map(|bits| i64::from(bits + 3))
        .sum()
}

#[cfg(test)]
#[test]
fn coefficient_stats_match_full_scan_and_cabac() {
    pub(super) fn check<const N: usize>() {
        let mut state = 0x1345_abcdu32;
        for density in [0, 1, 3, 10, 64, 256] {
            for _ in 0..12 {
                let mut expected = 0u64;
                let levels: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    if state >> 24 >= density { return 0; }
                    expected |= 1 << (y / 4 * (N / 4) + x / 4);
                    (state % 13 + 1) as i32 * if state & 1 != 0 { -1 } else { 1 }
                }));
                let stats = coefficient_stats(&levels);
                assert_eq!(stats.bits, approximate_coefficient_bits(&levels));
                #[cfg(all(target_arch = "aarch64", target_feature = "neon", r177_coefficient_bits, r286_group_bitmap))]
                assert_eq!(stats.groups.map_or(0, |mask| mask.get()), expected);
                for scan in [Scan::Diagonal, Scan::Horizontal, Scan::Vertical] {
                    let mut a = Cabac::counter(384);
                    let mut b = Cabac::counter(384);
                    let contexts = ResidualContexts::new(25, true, true);
                    contexts.clone().write_block(&mut a, &levels, true, scan, None, false);
                    contexts.clone().write_block_with_prefix(
                        &mut b, &levels, true, scan, None, false, None, stats.groups,
                    );
                    assert_eq!(a.count_checkpoint(), b.count_checkpoint());
                }
            }
        }
    }
    check::<16>();
    check::<32>();
}

#[cfg(test)]
#[test]
fn approximate_coefficient_bits_counts_signed_and_zero_levels() {
    pub(super) fn check<const N: usize>() {
        let levels = std::array::from_fn(|y| std::array::from_fn(|x| {
            [0, 1, -1, 2, -3, 255, -256, i32::MIN, i32::MAX][(x + 3 * y) % 9]
        }));
        let expected = levels.as_flattened().iter().map(|level: &i32| {
            let magnitude = level.unsigned_abs();
            if magnitude == 0 { 0 } else { i64::from(34 - magnitude.leading_zeros()) }
        }).sum::<i64>();
        assert_eq!(approximate_coefficient_bits::<N>(&levels), expected);
        assert_eq!(approximate_coefficient_bits(&[[0; N]; N]), 0);
        // Sparse block with a lone extreme coefficient in the final lane.
        let mut sparse = [[0i32; N]; N];
        sparse[N - 1][N - 1] = i32::MIN;
        assert_eq!(approximate_coefficient_bits::<N>(&sparse), 34);
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[cfg(test)]
#[test]
fn neon_block_narrow_subtract_and_flat_reconstruct_match_scalar() {
    pub(super) fn check<const N: usize>() {
        let source: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| ((x * 53 + y * 31) & 255) as i32));
        let predicted: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| ((x * 127 + y * 173) & 255) as i32));
        let expected_samples: Vec<u8> = predicted.as_flattened().iter().map(|&s| s as u8).collect();
        assert_eq!(b_reconstruction_samples(&predicted), expected_samples);
        let mut diff_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        assert!(!subtract_block_into(&source, &source, &mut diff_buf));
        let mut tweaked = source;
        tweaked[N - 1][N - 1] ^= 1;
        assert!(subtract_block_into(&source, &tweaked, &mut diff_buf));
        // SAFETY: subtract_block_into returned true, initializing diff_buf.
        let diff = unsafe { diff_buf.assume_init() };
        for y in 0..N {
            for x in 0..N {
                assert_eq!(diff[y][x], source[y][x] - tweaked[y][x]);
            }
        }
        for offset in [-300, -17, 0, 29, 300] {
            let mut recon_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
            let err = reconstruct_flat_distortion_uninit(&mut recon_buf, &predicted, &source, 8, offset);
            // SAFETY: reconstruct_flat_distortion_uninit initializes recon_buf.
            let recon = unsafe { recon_buf.assume_init() };
            let mut expected_err = 0i64;
            for y in 0..N {
                for x in 0..N {
                    let v = (predicted[y][x] + offset).clamp(0, 255);
                    assert_eq!(recon[y][x], v);
                    expected_err += i64::from(v - source[y][x]).pow(2);
                }
            }
            assert_eq!(err, expected_err);
        }
    }
    check::<4>();
    check::<8>();
    check::<16>();
    check::<32>();
}

#[inline]
pub(super) fn reconstruct_distortion<const N: usize>(
    residual: &mut [[i32; N]; N], prediction: &[[i32; N]; N], source: &[[i32; N]; N], depth: u8,
) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
    if depth == 8 && matches!(N, 4 | 8 | 16 | 32) && narrow_reconstruction() {
        return reconstruct_8::<N, false>(residual, prediction, source, 0);
    }
    let max_sample = (1 << depth) - 1;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r178_fused_reconstruction))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;

        let (residual, _) = residual.as_flattened_mut().as_chunks_mut::<4>();
        let (prediction, _) = prediction.as_flattened().as_chunks::<4>();
        let (source, _) = source.as_flattened().as_chunks::<4>();
        // Every load and store uses a complete four-sample slice. Widen the
        // squared products to match the scalar accumulator.
        return unsafe {
            let mut low = vdupq_n_s64(0);
            let mut high = low;
            let zero = vdupq_n_s32(0);
            let limit = vdupq_n_s32(max_sample);
            for ((out, base), original) in residual.iter_mut().zip(prediction).zip(source) {
                let value = vaddq_s32(vld1q_s32(out.as_ptr()), vld1q_s32(base.as_ptr()));
                let decoded = vmaxq_s32(zero, vminq_s32(limit, value));
                let diff = vsubq_s32(decoded, vld1q_s32(original.as_ptr()));
                let lo = vget_low_s32(diff);
                low = vmlal_s32(low, lo, lo);
                high = vmlal_high_s32(high, diff, diff);
                vst1q_s32(out.as_mut_ptr(), decoded);
            }
            vaddvq_s64(vaddq_s64(low, high))
        };
    }
    let mut distortion = 0;
    for ((decoded, &predictor), &original) in residual.iter_mut().flatten()
        .zip(prediction.iter().flatten()).zip(source.iter().flatten())
    {
        *decoded = (*decoded + predictor).clamp(0, max_sample);
        distortion += i64::from(*decoded - original).pow(2);
    }
    distortion
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
#[inline(always)]
pub(super) fn narrow_reconstruction() -> bool {
    crate::preset::hot_tuning().narrow_reconstruction()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
pub(super) fn reconstruct_8<const N: usize, const FLAT: bool>(
    output: &mut [[i32; N]; N], prediction: &[[i32; N]; N], source: &[[i32; N]; N], offset: i32,
) -> i64 {
    use std::arch::aarch64::*;
    debug_assert!(matches!(N, 4 | 8 | 16 | 32));
    let out_ptr = output.as_mut_ptr().cast::<i32>();
    let pred_ptr = prediction.as_ptr().cast::<i32>();
    let src_ptr = source.as_ptr().cast::<i32>();
    // The sum of 32×32 squared eight-bit errors fits in a signed word.
    // `N in {4, 8, 16, 32}` implies `16 | N * N`; four independent accumulators
    // hide the 3-cycle MLA latency on Apple Silicon.
    unsafe {
        let zero = vdupq_n_s32(0);
        let limit = vdupq_n_s32(255);
        let off = vdupq_n_s32(offset);
        let mut s0 = zero;
        let mut s1 = zero;
        let mut s2 = zero;
        let mut s3 = zero;
        for i in (0..N * N).step_by(16) {
            let r0 = if FLAT { off } else { vld1q_s32(out_ptr.add(i)) };
            let r1 = if FLAT { off } else { vld1q_s32(out_ptr.add(i + 4)) };
            let r2 = if FLAT { off } else { vld1q_s32(out_ptr.add(i + 8)) };
            let r3 = if FLAT { off } else { vld1q_s32(out_ptr.add(i + 12)) };
            let d0 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r0, vld1q_s32(pred_ptr.add(i)))));
            let d1 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r1, vld1q_s32(pred_ptr.add(i + 4)))));
            let d2 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r2, vld1q_s32(pred_ptr.add(i + 8)))));
            let d3 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(r3, vld1q_s32(pred_ptr.add(i + 12)))));
            let e0 = vsubq_s32(d0, vld1q_s32(src_ptr.add(i)));
            let e1 = vsubq_s32(d1, vld1q_s32(src_ptr.add(i + 4)));
            let e2 = vsubq_s32(d2, vld1q_s32(src_ptr.add(i + 8)));
            let e3 = vsubq_s32(d3, vld1q_s32(src_ptr.add(i + 12)));
            s0 = vmlaq_s32(s0, e0, e0);
            s1 = vmlaq_s32(s1, e1, e1);
            s2 = vmlaq_s32(s2, e2, e2);
            s3 = vmlaq_s32(s3, e3, e3);
            vst1q_s32(out_ptr.add(i), d0);
            vst1q_s32(out_ptr.add(i + 4), d1);
            vst1q_s32(out_ptr.add(i + 8), d2);
            vst1q_s32(out_ptr.add(i + 12), d3);
        }
        i64::from(vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3))))
    }
}

#[inline]
pub(super) fn reconstruct_flat_distortion_uninit<const N: usize>(
    output: &mut std::mem::MaybeUninit<[[i32; N]; N]>, prediction: &[[i32; N]; N], source: &[[i32; N]; N],
    depth: u8, offset: i32,
) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
    if depth == 8 && matches!(N, 4 | 8 | 16 | 32) && narrow_reconstruction() {
        use std::arch::aarch64::*;
        let out_ptr = output.as_mut_ptr().cast::<i32>();
        let pred_ptr = prediction.as_ptr().cast::<i32>();
        let src_ptr = source.as_ptr().cast::<i32>();
        // SAFETY: output has N*N i32 slots (16 | N*N); every slot is written before returning.
        return unsafe {
            let zero = vdupq_n_s32(0);
            let limit = vdupq_n_s32(255);
            let off = vdupq_n_s32(offset);
            let mut s0 = zero;
            let mut s1 = zero;
            let mut s2 = zero;
            let mut s3 = zero;
            for i in (0..N * N).step_by(16) {
                let d0 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i)))));
                let d1 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i + 4)))));
                let d2 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i + 8)))));
                let d3 = vmaxq_s32(zero, vminq_s32(limit, vaddq_s32(off, vld1q_s32(pred_ptr.add(i + 12)))));
                let e0 = vsubq_s32(d0, vld1q_s32(src_ptr.add(i)));
                let e1 = vsubq_s32(d1, vld1q_s32(src_ptr.add(i + 4)));
                let e2 = vsubq_s32(d2, vld1q_s32(src_ptr.add(i + 8)));
                let e3 = vsubq_s32(d3, vld1q_s32(src_ptr.add(i + 12)));
                s0 = vmlaq_s32(s0, e0, e0);
                s1 = vmlaq_s32(s1, e1, e1);
                s2 = vmlaq_s32(s2, e2, e2);
                s3 = vmlaq_s32(s3, e3, e3);
                vst1q_s32(out_ptr.add(i), d0);
                vst1q_s32(out_ptr.add(i + 4), d1);
                vst1q_s32(out_ptr.add(i + 8), d2);
                vst1q_s32(out_ptr.add(i + 12), d3);
            }
            i64::from(vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3))))
        };
    }
    let buf = output.write([[offset; N]; N]);
    reconstruct_distortion(buf, prediction, source, depth)
}

#[inline]
pub(super) fn subtract_block_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    out: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if N.is_multiple_of(4) {
        use std::arch::aarch64::*;
        let src_ptr = source.as_ptr().cast::<i32>();
        let pred_ptr = predicted.as_ptr().cast::<i32>();
        let out_ptr = out.as_mut_ptr().cast::<i32>();
        // SAFETY: source, predicted, and out all hold N*N i32 elements, and `4 | N` implies `16 | N*N`.
        unsafe {
            let mut nz0 = vdupq_n_s32(0);
            let mut nz1 = nz0;
            let mut nz2 = nz0;
            let mut nz3 = nz0;
            for i in (0..N * N).step_by(16) {
                let d0 = vsubq_s32(vld1q_s32(src_ptr.add(i)), vld1q_s32(pred_ptr.add(i)));
                let d1 = vsubq_s32(vld1q_s32(src_ptr.add(i + 4)), vld1q_s32(pred_ptr.add(i + 4)));
                let d2 = vsubq_s32(vld1q_s32(src_ptr.add(i + 8)), vld1q_s32(pred_ptr.add(i + 8)));
                let d3 = vsubq_s32(vld1q_s32(src_ptr.add(i + 12)), vld1q_s32(pred_ptr.add(i + 12)));
                nz0 = vorrq_s32(nz0, d0);
                nz1 = vorrq_s32(nz1, d1);
                nz2 = vorrq_s32(nz2, d2);
                nz3 = vorrq_s32(nz3, d3);
                vst1q_s32(out_ptr.add(i), d0);
                vst1q_s32(out_ptr.add(i + 4), d1);
                vst1q_s32(out_ptr.add(i + 8), d2);
                vst1q_s32(out_ptr.add(i + 12), d3);
            }
            let nonzero = vorrq_s32(vorrq_s32(nz0, nz1), vorrq_s32(nz2, nz3));
            return vmaxvq_u32(vreinterpretq_u32_s32(nonzero)) != 0;
        }
    }
    if source == predicted {
        return false;
    }
    out.write(std::array::from_fn(|dy| std::array::from_fn(|dx| source[dy][dx] - predicted[dy][dx])));
    true
}

#[inline]
pub(super) fn reconstruct_flat_distortion<const N: usize>(
    output: &mut [[i32; N]; N], prediction: &[[i32; N]; N], source: &[[i32; N]; N],
    depth: u8, offset: i32,
) -> i64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
    if depth == 8 && matches!(N, 4 | 8 | 16 | 32) && narrow_reconstruction() {
        return reconstruct_8::<N, true>(output, prediction, source, offset);
    }
    *output = [[offset; N]; N];
    reconstruct_distortion(output, prediction, source, depth)
}

#[cfg(test)]
#[test]
fn residual_reconstruction_clips_before_accumulating_error() {
    pub(super) fn check<const N: usize>(depth: u8) {
        let limit = (1 << depth) - 1;
        let prediction = std::array::from_fn(|y| {
            std::array::from_fn(|x| ((x * 127 + y * 173) as i32) & limit)
        });
        let source = std::array::from_fn(|y| {
            std::array::from_fn(|x| ((x * 53 + y * 31) as i32) & limit)
        });
        let mut residual: [[i32; N]; N] = std::array::from_fn(|y| {
            std::array::from_fn(|x| [-32768, -120, -1, 0, 1, 120, 32767][(x + y * 13) % 7])
        });
        let expected: [[i32; N]; N] = std::array::from_fn(|y| std::array::from_fn(|x| {
            (residual[y][x] + prediction[y][x]).clamp(0, limit)
        }));
        let error = expected.iter().flatten().zip(source.iter().flatten())
            .map(|(a, b)| i64::from(a - b).pow(2)).sum();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r336_reconstruct8))]
        if depth == 8 {
            let mut vector = residual;
            assert_eq!(reconstruct_8::<N, false>(&mut vector, &prediction, &source, 0), error);
            assert_eq!(vector, expected);
            for offset in [-32768, -101, 0, 117, 32767] {
                let pixels = prediction.map(|row| row.map(|p| (p + offset).clamp(0, 255)));
                let flat_error = pixels.iter().flatten().zip(source.iter().flatten())
                    .map(|(a, b)| i64::from(a - b).pow(2)).sum::<i64>();
                assert_eq!(reconstruct_8::<N, true>(&mut vector, &prediction, &source, offset), flat_error);
                assert_eq!(vector, pixels);
            }
        }
        assert_eq!(reconstruct_distortion(&mut residual, &prediction, &source, depth), error);
        assert_eq!(residual, expected);
    }
    for depth in [8, 10] {
        check::<4>(depth);
        check::<8>(depth);
        check::<16>(depth);
        check::<32>(depth);
    }
}

pub(super) fn joint_group_tile_error_limit() -> Option<i64> {
    crate::scoped_once!(Option<i64>, || {
        crate::preset::tuning_var("R226_RDOQ_TILE_ERROR").ok()?.parse::<i64>().ok().map(|n| n.clamp(0, 32))
    })
}

pub(super) fn group_trial_preserves_tiles<const N: usize>(
    source: &[[i32; N]; N],
    before: &[[i32; N]; N],
    after: &[[i32; N]; N],
    max_error: i64,
) -> bool {
    let side = N.min(8);
    for y in (0..N).step_by(side) {
        for x in (0..N).step_by(side) {
            let mut delta = 0i64;
            for y in y..y+side {
                for x in x..x+side {
                    delta += i64::from(source[y][x] - after[y][x]).pow(2)
                        - i64::from(source[y][x] - before[y][x]).pow(2);
                }
            }
            if delta > max_error {
                return false;
            }
        }
    }
    true
}

pub(super) fn consider_zero_residual_check<const N: usize>(
    source: &[[i32; N]; N], predicted: &[[i32; N]; N],
    coded_cost: i64, coded_distortion: i64, coded_reconstructed: &[[i32; N]; N],
    lambda: i64, allowance: i64, structure: Option<i64>, local_mean_milli: Option<i64>,
) -> Option<(i64, i64)> {
    if allowance == 0 { return None; }
    let area = (N * N) as i64;
    let gain = coded_cost - coded_distortion - lambda;
    let limit = coded_distortion + (gain * 3 / 4).min(area * allowance / 10);
    let mut error = 0;
    let mut bias = 0;
    for (row, prediction) in source.iter().zip(predicted) {
        for (&a, &b) in row.iter().zip(prediction) {
            let diff = i64::from(a - b);
            error += diff * diff;
            bias += diff;
        }
        if error > limit { return None; }
    }
    if bias.abs() > area || structure.is_some_and(|guard|
        !texture_permits(source, coded_reconstructed, predicted, guard, 8)) {
        return None;
    }
    if !local_omission_preserves_mean(source, predicted, coded_reconstructed, local_mean_milli) {
        return None;
    }
    Some((error + lambda, error))
}

pub(super) fn solve_prediction_bounded<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>)->Coefficients,
    ceiling: i64,
) -> Option<SolvedBlock<N>> {
    solve_prepared_prediction(source, predicted, scan, default_kind, depth, options, scale, lambda,
        wrap, ceiling, None, i64::MAX)
}

pub(super) fn solve_inter_coefficients<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance: i64,
) -> Option<SolvedBlock<N>> {
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let meta = solve_inter_coefficients_into(
        source, predicted, scan, kind, depth, options, scale, lambda, wrap, ceiling, prepared, acceptance, &mut recon,
    )?;
    // SAFETY: solve_inter_coefficients_into initialized recon before returning Some.
    Some(meta.into_block(unsafe { recon.assume_init() }))
}

pub(super) fn solve_inter_coefficients_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance: i64,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    let percent = options.residual_rate.map_or(100, |rate| rate.temporal_price[usize::from(rate.chroma)]);
    let price = (lambda * percent / 100).max(1);
    if price != lambda {
        let mut residual_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        if !subtract_block_into(source, predicted, &mut residual_buf) {
            if lambda < ceiling {
                out_reconstructed.write(*predicted);
                return Some(SolvedMeta {
                    cost: lambda,
                    distortion: 0,
                    block: Block { coefficients: None, scan, skip: false },
                });
            }
            return None;
        }
        // SAFETY: subtract_block_into initialized every element of residual_buf before returning true.
        let residual = unsafe { residual_buf.assume_init_ref() };
        let widen = |limit: i64| {
            if price <= lambda || limit <= 0 || limit == i64::MAX {
                return limit;
            }
            let scaled = (i128::from(limit) * i128::from(price) + i128::from(lambda - 1))
                / i128::from(lambda);
            scaled.min(i128::from(i64::MAX)) as i64
        };
        let mut cached_transform = std::mem::MaybeUninit::<[[i64; N]; N]>::uninit();
        let mut has_cached_transform = false;
        if let Some(mut meta) = solve_prepared_residual_into(
            source, predicted, residual, scan, kind, depth,
            options, scale, price, wrap, widen(ceiling), prepared,
            Some((&mut cached_transform, &mut has_cached_transform)), widen(acceptance), out_reconstructed,
        ) {
            // Compare the chosen coefficients with other motion and coding
            // units at the ordinary rate weight.
            meta.cost = meta.distortion + (meta.cost - meta.distortion) * lambda / price;
            if meta.cost < ceiling {
                return Some(meta);
            }
        }
        // SAFETY: cached_transform is initialized iff has_cached_transform is true.
        let cached_ref = has_cached_transform.then(|| unsafe { cached_transform.assume_init_ref() });
        return solve_prepared_residual_into(
            source, predicted, residual, scan, kind, depth,
            options, scale, lambda, wrap, ceiling, prepared.or(cached_ref), None, acceptance, out_reconstructed,
        );
    }
    solve_prepared_prediction_into(source, predicted, scan, kind, depth,
        options, scale, lambda, wrap, ceiling, prepared, acceptance, out_reconstructed)
}

pub(super) fn solve_prepared_prediction<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance_limit: i64,
) -> Option<SolvedBlock<N>> {
    let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    let meta = solve_prepared_prediction_into(
        source, predicted, scan, default_kind, depth, options, scale, lambda,
        wrap, ceiling, prepared, acceptance_limit, &mut recon,
    )?;
    // SAFETY: solve_prepared_prediction_into initialized recon before returning Some.
    Some(meta.into_block(unsafe { recon.assume_init() }))
}

pub(super) fn solve_prepared_prediction_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    acceptance_limit: i64,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    let mut residual_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
    if !subtract_block_into(source, predicted, &mut residual_buf) {
        // Both transform choices code no coefficients; the first wins ties.
        if lambda < ceiling {
            out_reconstructed.write(*predicted);
            return Some(SolvedMeta {
                cost: lambda,
                distortion: 0,
                block: Block {
                    coefficients: None,
                    scan,
                    skip: false,
                },
            });
        }
        return None;
    }
    // SAFETY: subtract_block_into initialized every element of residual_buf before returning true.
    let residual = unsafe { residual_buf.assume_init_ref() };
    solve_prepared_residual_into(
        source, predicted, residual, scan, default_kind, depth,
        options, scale, lambda, wrap, ceiling, prepared, None, acceptance_limit, out_reconstructed,
    )
}

pub(super) fn solve_prepared_residual_into<const N: usize>(
    source: &[[i32; N]; N],
    predicted: &[[i32; N]; N],
    residual: &[[i32; N]; N],
    scan: Scan,
    default_kind: Kind,
    depth: u8,
    options: AdaptiveOptions,
    scale: i32,
    lambda: i64,
    wrap: fn(CoeffBuf<N>) -> Coefficients,
    ceiling: i64,
    prepared: Option<&[[i64; N]; N]>,
    cache_transform: Option<(&mut std::mem::MaybeUninit<[[i64; N]; N]>, &mut bool)>,
    acceptance_limit: i64,
    out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
) -> Option<SolvedMeta> {
    if depth == 8 && default_kind == Kind::Dct {
        if let Some(policy) = options.residual_rate
            .filter(|rate| rate.predicted && !rate.chroma).and_then(|rate| rate.early_zero)
        {
            if let Some(error) = prediction_only_error(residual, policy, lambda, ceiling) {
                out_reconstructed.write(*predicted);
                return Some(SolvedMeta {
                    cost: error + lambda,
                    distortion: error,
                    block: Block { coefficients: None, scan, skip: false },
                });
            }
        }
    }
    let ceiling = if cfg!(r301_plane_ceiling) && N >= 8 && acceptance_limit < ceiling {
        finalist_residual_ceiling(residual, depth, default_kind, options.residual_rate, lambda,
            ceiling, acceptance_limit)
    } else {
        ceiling
    };
    let trial = options.residual_trial;
    // `ResidualRate::bits` ignores `previous` when the plane/size matches and `weight == 100`
    // because `previous * (100 - 100) == 0`.
    let needs_previous_bits = options.residual_rate.is_none_or(|rate| {
        N < rate.min_side
            || rate.planes & (1 << usize::from(rate.chroma)) == 0
            || rate.weight != 100
    });
    let report_rate = options.residual_rate.is_some_and(|rate| rate.cache.report);
    let bit_cost_of = |kind: Kind, coefficients: &[[i32; N]; N], stats: CoefficientStats, only_dc: bool| {
        let active = stats.bits;
        let bits = if needs_previous_bits && trial.rate != 0 && active != 0 {
            residual_bits(coefficients, active, trial.rate)
        } else { active };
        let bits = if active > 0 {
            options.residual_rate.map_or(bits, |rate| {
                rate.bits(coefficients, scan, (N == 4 && options.transform_skip).then_some(kind == Kind::Skip),
                    options.picture.hide_signs, bits, stats, only_dc)
            })
        } else { bits };
        lambda * (bits + 1)
    };
    let reconstruct_into = |kind: Kind, coefficients: &[[i32; N]; N], active: i64, only_dc: bool,
                            reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>| {
        if active == 0 {
            reconstruct_flat_distortion_uninit(reconstructed, predicted, source, depth, 0)
        } else if kind == Kind::Dct && only_dc {
            let offset = transform::inverse_dc::<N>(coefficients[0][0], scale, depth);
            reconstruct_flat_distortion_uninit(reconstructed, predicted, source, depth, offset)
        } else {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8))]
            let fused = if depth == 8 && narrow_reconstruction() {
                transform::inverse_reconstruct_8(coefficients, scale, kind, options.scaling,
                    active, options.inverse_search, predicted, source, reconstructed)
            } else { None };
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", r149_inverse_neon, r336_reconstruct8)))]
            let fused: Option<i64> = None;
            // SAFETY: both inverse paths initialize every sample before returning a cost.
            fused.unwrap_or_else(|| unsafe {
                transform::inverse_candidate_ptr(coefficients, scale, kind, depth,
                    options.scaling, active, options.inverse_search,
                    reconstructed.as_mut_ptr().cast::<[i32; N]>());
                reconstruct_distortion(reconstructed.assume_init_mut(), predicted, source, depth)
            })
        }
    };
    let psy_strength = if N >= 8 && !options.residual_rate.is_some_and(|rate| rate.chroma) {
        psy_rd_strength()
    } else {
        0
    };
    let src_ac_energy = if psy_strength != 0 { block_ac_energy(source) } else { 0 };
    let psy_penalty = |rec: &[[i32; N]; N]| -> i64 {
        if psy_strength == 0 {
            0
        } else {
            let loss = (src_ac_energy - block_ac_energy(rec)).max(0);
            (loss * psy_strength * lambda) >> 10
        }
    };
    let evaluate = |kind: Kind, coefficients: &[[i32; N]; N], bound: Option<(i64, i64)>,
                    keep_base: bool, rate_first: bool,
                    reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>| {
        let stats = coefficient_stats(coefficients);
        let active = stats.bits;
        let dc = coefficients[0][0].unsigned_abs().checked_ilog2();
        let only_dc = dc.is_some_and(|log| active == i64::from(3 + log));
        let bit_cost = || bit_cost_of(kind, coefficients, stats, only_dc);
        // Lower bound on CABAC residual bits: every coded block requires at least
        // `active / 4` bits (bypass sign/Rice bins alone exceed 0.31 * active).
        // Rejecting hopeless candidates before inverse DCT / CABAC is 100% bit-exact.
        let min_rate = lambda * ((active >> 2) + 1);
        if !keep_base && bound.is_some_and(|(_, limit)| min_rate >= limit) {
            return None;
        }
        let known_rate = rate_first.then(bit_cost);
        if known_rate.zip(bound).is_some_and(|(rate, (_, limit))| rate >= limit) {
            return None;
        }
        let distortion = reconstruct_into(kind, coefficients, active, only_dc, reconstructed);
        let over_bound = bound.is_some_and(|(max_distortion, best_cost)| {
            distortion > max_distortion || distortion + min_rate >= best_cost
        });
        if over_bound && !keep_base {
            return None;
        }
        let psy = if psy_strength != 0 && !over_bound {
            // SAFETY: reconstruct_into initialized every sample of reconstructed.
            psy_penalty(unsafe { reconstructed.assume_init_ref() })
        } else {
            0
        };
        let cost = if over_bound {
            bound.unwrap().1
        } else {
            distortion + psy + known_rate.unwrap_or_else(bit_cost)
        };
        Some((cost, distortion, active != 0))
    };
    let trial = if trial.anchor && (N<trial.min_size || N>trial.max_size) {residual_trial(false)} else {trial};
    let (ac,group)=(trial.ac,trial.group);
    let suffix = if trial.anchor { residual_suffix_strength() } else { 0 };
    let suffix_rate = options.residual_rate.filter(|rate| !rate.chroma || rate.chroma_pruning)
        .map_or(0, |rate| lambda * rate.suffix_rate_percent / 100);
    let shrink_rate = options.residual_rate.filter(|rate| !rate.chroma || rate.chroma_pruning)
        .map_or(0, |rate| lambda * rate.shrink_rate_percent / 100);
    let group_refinement = options.residual_rate.filter(|rate| !rate.chroma)
        .and_then(|rate| rate.group_refinement).map(|setting| (setting, lambda));
    let group_search = options.residual_rate
        .and_then(|rate| rate.group_candidate(N, lambda, options.picture.hide_signs));
    let rdoq = options.rdoq && !options.residual_rate.is_some_and(|rate| rate.chroma && rate.nearest_chroma);
    let low_frequency = options.residual_rate.filter(|rate| !rate.chroma)
        .and_then(|rate| rate.low_frequency_trial)
        .filter(|&(minimum, _)| N >= minimum)
        .map_or(0, |(_, side)| side);
    let prepared_ref = match (prepared, cache_transform) {
        (Some(p), _) => Some(p),
        (None, Some((slot, ready))) => {
            let first = residual[0][0];
            if default_kind == Kind::Dct && residual.iter().flatten().all(|&s| s == first) {
                None
            } else {
                if !*ready {
                    slot.write(transform::forward_for_variants(residual, default_kind, depth));
                    *ready = true;
                }
                // SAFETY: slot was initialized above or on a prior call when `*ready` became true.
                Some(unsafe { slot.assume_init_ref() })
            }
        }
        (None, None) => None,
    };
    let still_trellis = (options.still_trellis_strength > 0)
        .then(|| (crate::heic::residual::LiveTrellis::still(), options.still_trellis_all_scans));
    let mut baseline = [[0; N]; N];
    let mut trial_levels = [const { transform::VariantSlot::empty() }; 8];
    transform::quantize_variants_into(
        residual, scale, options.picture, default_kind, depth, rdoq, scan, ac, group, trial.staged, trial.targeted, options.scaling, suffix, suffix_rate, shrink_rate, group_refinement, low_frequency, group_search.as_ref(), still_trellis,
        &mut baseline, prepared_ref, options.temporal_ac_bias, &mut trial_levels,
    );
    let bounded = ceiling != i64::MAX && N > 4;
    let any_trial = trial_levels.iter().any(transform::VariantSlot::is_some);
    let alternatives = bounded && any_trial;
    // With a distortion guard the baseline reconstruction also constrains
    // the pruned coefficient sets. Four-pixel transform-skip selection
    // needs the original coded/uncoded decision even above the ceiling.
    let limited = bounded && (trial.guard != 0 || !alternatives);
    let initial = evaluate(default_kind, &baseline, limited.then_some((i64::MAX, ceiling)),
        limited && alternatives, limited && !alternatives, out_reconstructed)?;
    // SAFETY: evaluate initialized all elements of out_reconstructed before returning Some.
    let initial_pixels = unsafe { out_reconstructed.assume_init_ref() };
    let mut skip = default_kind == Kind::Skip;
    let mut skip_levels: Option<CoeffBuf<N>> = None;
    let mut best_variant = None;
    let best = if !any_trial && !(N == 4 && options.transform_skip && (initial.2 || initial.1 > 3 * lambda)) {
        if initial.0 >= ceiling {
            return None;
        }
        initial
    } else {
        let mut trial_pixels = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let mut best_pixels = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let (mut work, mut winner) = (&mut trial_pixels, &mut best_pixels);
        let mut candidate: Option<(i64, i64, bool)> = None;
        let mut best_cost = initial.0;
        let mut tex_cache = TextureRefCache::new(source, initial_pixels, trial.span);
        for (index, entry) in trial_levels.iter().enumerate() {
            let Some(levels) = entry.as_ref() else { continue; };
            let guard = if low_frequency != 0 && matches!(index, 5 | 6) {
                trial.guard.min(low_frequency_guard())
            } else {
                trial.guard
            };
            let limit = if limited { best_cost.min(ceiling) } else { best_cost };
            let bound = (guard != 0).then_some((initial.1 + (N * N) as i64 * guard / 10, limit));
            let rate_first = cfg!(r257_rate_before_inverse) && N >= 16 && bound.is_some()
                && options.residual_rate.is_some_and(|rate| rate.predicted);
            if let Some((max_distortion, limit)) = bound && !report_rate {
                let stats = coefficient_stats(levels);
                let active = stats.bits;
                let min_rate = lambda * ((active >> 2) + 1);
                if min_rate >= limit {
                    continue;
                }
                let dc = levels[0][0].unsigned_abs().checked_ilog2();
                let only_dc = dc.is_some_and(|log| active == i64::from(3 + log));
                let distortion = reconstruct_into(default_kind, levels, active, only_dc, work);
                if distortion > max_distortion || distortion + min_rate >= limit {
                    continue;
                }
                // SAFETY: reconstruct_into initialized all elements of work.
                let work_ref = unsafe { work.assume_init_ref() };
                let group_before = if index == 3 && group_search.is_some()
                    && let Some(max_error) = joint_group_tile_error_limit()
                {
                    let before = candidate.unwrap_or(initial);
                    // SAFETY: winner is initialized whenever candidate.is_some().
                    let before_pixels = if candidate.is_some() {
                        unsafe { winner.assume_init_ref() }
                    } else {
                        initial_pixels
                    };
                    if distortion > before.1
                        || !group_trial_preserves_tiles(source, before_pixels, work_ref, max_error)
                    {
                        continue;
                    }
                    Some(before.0)
                } else {
                    None
                };
                if !tex_cache.permits(work_ref, guard) {
                    continue;
                }
                let rate = bit_cost_of(default_kind, levels, stats, only_dc);
                if rate_first && rate >= limit {
                    continue;
                }
                let cost = distortion + psy_penalty(work_ref) + rate;
                if group_before.is_some_and(|before_cost| cost >= before_cost) {
                    continue;
                }
                if cost < best_cost {
                    best_cost = cost;
                    candidate = Some((cost, distortion, active != 0));
                    std::mem::swap(&mut winner, &mut work);
                    best_variant = Some(index);
                }
                continue;
            }
            let Some(pruned) = evaluate(default_kind, levels, bound, false, rate_first, work) else { continue; };
            // SAFETY: evaluate initialized all elements of work before returning Some.
            let work_ref = unsafe { work.assume_init_ref() };
            if index == 3 && group_search.is_some() && let Some(max_error) = joint_group_tile_error_limit() {
                let before = candidate.unwrap_or(initial);
                // SAFETY: winner is initialized whenever candidate.is_some().
                let before_pixels = if candidate.is_some() { unsafe { winner.assume_init_ref() } } else { initial_pixels };
                if pruned.0 >= before.0 || pruned.1 > before.1
                    || !group_trial_preserves_tiles(source, before_pixels, work_ref, max_error)
                {
                    continue;
                }
            }
            if guard == 0 ||
                pruned.0 < best_cost
                && tex_cache.permits(work_ref, guard)
            {
                best_cost = pruned.0;
                candidate = Some(pruned);
                std::mem::swap(&mut winner, &mut work);
                best_variant = Some(index);
            }
        }
        let mut best = candidate.unwrap_or(initial);
        let mut winner_ptr: Option<*const [[i32; N]; N]> = candidate.map(|_| winner.as_ptr());
        // A zero block reconstructs the same prediction under either transform.
        // Coding even one coefficient costs at least three extra bits.
        if N == 4 && options.transform_skip && (best.2 || best.1 > 3 * lambda) {
            let levels = transform::quantize_block(*residual,scale,options.picture,Kind::Skip,rdoq,scan);
            if let Some(alternate) = evaluate(Kind::Skip, &levels, Some((i64::MAX, best.0)), false, false, work)
                && alternate.0 < best.0
            {
                best = alternate;
                winner_ptr = Some(work.as_ptr());
                best_variant = None;
                skip_levels = Some(CoeffBuf::from_ref(&levels));
                skip = true;
            }
        }
        if best.0 >= ceiling {
            return None;
        }
        if let Some(src_ptr) = winner_ptr {
            // SAFETY: `src_ptr` points to initialized local stack buffer (`winner` or `work`),
            // strictly disjoint from `out_reconstructed`, and `initial_pixels` is no longer live.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, out_reconstructed.as_mut_ptr(), 1);
            }
        }
        best
    };
    let (cost, distortion, coded) = best;
    if let Some(rate) = options.residual_rate.filter(|_| coded) {
        if let Some(policy) = rate.chroma_rd.filter(|policy|
            !policy.late && depth == 8 && default_kind == Kind::Dct && !skip && rate.chroma
                && N >= policy.minimum_side && (1 << u8::from(rate.chroma_intra)) & policy.scope != 0
        ) {
            let levels = best_variant.and_then(|i| trial_levels[i].as_ref()).unwrap_or(&baseline);
            let solved = SolvedBlock {
                cost,
                distortion,
                block: Block { coefficients: None, scan, skip },
                // SAFETY: out_reconstructed is initialized before reaching here.
                reconstructed: unsafe { *out_reconstructed.assume_init_ref() },
            };
            if let Some(trial) = search_chroma_residual(
                source, predicted, residual, levels, &solved,
                options, scale, lambda, ceiling, wrap, policy, None,
            ) {
                out_reconstructed.write(trial.reconstructed);
                return Some(SolvedMeta {
                    cost: trial.cost,
                    distortion: trial.distortion,
                    block: trial.block,
                });
            }
        }
        if let Some(settings) = rate.zero {
            let allowance = settings.allowance[usize::from(rate.chroma)];
            if allowance != 0 {
                // SAFETY: out_reconstructed is initialized before reaching here.
                let coded_reconstructed = unsafe { out_reconstructed.assume_init_ref() };
                if let Some((zero_cost, zero_distortion)) = consider_zero_residual_check(
                    source, predicted, cost, distortion, coded_reconstructed, lambda,
                    allowance, (!rate.chroma).then_some(settings.luma_structure),
                    settings.mean_limit(rate.chroma),
                ) {
                    out_reconstructed.write(*predicted);
                    return Some(SolvedMeta {
                        cost: zero_cost,
                        distortion: zero_distortion,
                        block: Block { coefficients: None, scan: Scan::Diagonal, skip: false },
                    });
                }
            }
        }
    }
    let coefficients = if coded {
        let levels = match best_variant {
            Some(index) => trial_levels[index].to_coeff_buf().unwrap(),
            None => skip_levels.unwrap_or_else(|| CoeffBuf::from_ref(&baseline)),
        };
        Some(wrap(levels))
    } else {
        None
    };
    Some(SolvedMeta {
        cost,
        distortion,
        block: Block { coefficients, scan, skip },
    })
}

pub(super) fn b_cabac_initialization(role: u8, poc: u8) -> bool {
    let roles = (&crate::scoped_once!(u8, || crate::preset::tuning_var("R177_B_CABAC_INIT").ok()
        .and_then(|value| value.parse().ok()).unwrap_or(0)));
    if roles & role == 0 {
        return false;
    }
    role != 8 || (&crate::scoped_once!(Option<[bool; 256]>, || {
        let input = crate::preset::tuning_var("R260_LEAF_CABAC_PICTURES").ok()?;
        let mut enabled = [false; 256];
        for picture in input.split(',').filter(|picture| !picture.is_empty()) {
            enabled[usize::from(picture.parse::<u8>().expect("CABAC picture number"))] = true;
        }
        Some(enabled)
    })).as_ref().is_none_or(|enabled| enabled[usize::from(poc)])
}
