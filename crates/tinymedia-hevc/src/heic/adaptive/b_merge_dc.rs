use super::*;

#[derive(Clone, Copy)]
pub(super) struct DcMergePolicy {
    pub(super) motion: SameMotionPolicy,
}

impl DcMergePolicy {
    pub(super) fn for_picture(poc: u8, role: u8, depth: u8) -> Option<Self> {
        let (policy, roles, position) = (crate::scoped_once!(Option<(DcMergePolicy, u8, Option<u8>)>, || {
            let mut motion = same_motion_policy();
            match crate::preset::tuning_var("R346_B_MERGE_DC").as_deref() {
                Ok("guarded") => {},
                Ok("strict") => {
                    motion.luma = 0;
                    motion.chroma = 0;
                    motion.chroma_bias = 0;
                }
                _ => return None,
            }
            let roles = crate::preset::tuning_var("R346_B_MERGE_DC_ROLES").ok().and_then(|raw| raw.parse().ok()).unwrap_or(14);
            let picture = crate::preset::tuning_var("R346_B_MERGE_DC_PICTURE").ok().and_then(|raw| raw.parse().ok());
            Some((Self { motion }, roles, picture))
        }))?;
        (depth == 8 && role & roles != 0 && position.is_none_or(|selected| selected == poc)).then_some(policy)
    }
}

pub(super) struct DcMergeTrace {
    pub(super) poc: u8,
    pub(super) role: u8,
    pub(super) preview: bool,
}

std::thread_local! {
    static DC_MERGE_COUNTS: std::cell::Cell<[[u32; 2]; 3]> = const { std::cell::Cell::new([[0; 2]; 3]) };
}

impl DcMergeTrace {
    pub(super) fn enabled() -> bool {
        crate::scoped_once!(bool, || crate::preset::tuning_var("R346_DC_TRACE").as_deref() == Ok("1"))
    }

    pub(super) fn begin(poc: u8, role: u8, preview: bool) -> Option<Self> {
        Self::enabled().then(|| {
            DC_MERGE_COUNTS.set([[0; 2]; 3]);
            Self { poc, role, preview }
        })
    }

    pub(super) fn note(side: usize, accepted: bool) {
        if Self::enabled() {
            let mut counts = DC_MERGE_COUNTS.get();
            counts[(side.ilog2() - 3) as usize][usize::from(accepted)] += 1;
            DC_MERGE_COUNTS.set(counts);
        }
    }
}

impl Drop for DcMergeTrace {
    fn drop(&mut self) {
        eprintln!("R346_DC\t{}\t{}\t{}\t{:?}", self.poc, self.role, u8::from(self.preview), DC_MERGE_COUNTS.get());
    }
}

pub(super) fn dc_level<const N: usize>(difference: i64, scale: i32) -> i32 {
    let step = 64 * N as i64 * i64::from(scale);
    let coefficient = 4096 * difference;
    (((coefficient.abs() + step / 2) / step) * coefficient.signum()) as i32
}

pub(super) fn dc_coefficients(side: usize, level: i32) -> Option<Coefficients> {
    if level == 0 { return None; }
    Some(match side {
        4 => Coefficients::N4(CoeffBuf::dc(level)),
        8 => Coefficients::N8(CoeffBuf::dc(level)),
        16 => Coefficients::N16(CoeffBuf::dc(level)),
        32 => Coefficients::N32(CoeffBuf::dc(level)),
        _ => unreachable!(),
    })
}

pub(super) fn prepare_dc_plane<const N: usize, T: Copy + Into<i32>>(
    plane: &Plane<'_, T>, reference: &[u8], [x, y]: [usize; 2], component: usize, scale: i32,
    decision: &SameMotionDecision<'_>, remaining: i64, output: &mut [u8],
) -> Option<(i64,i32)> {
    let mut prediction = reconstruct_inter_prediction::<N, _>(
        plane, reference, [x, y], component, &decision.predictions,
    );
    let source = plane.source_block::<N>(x,y);
    let difference = source.iter().flatten().zip(prediction.iter().flatten())
        .map(|(&a,&b)| i64::from(a-b)).sum();
    let level = dc_level::<N>(difference, scale);
    if level != 0 {
        let correction = crate::heic::transform::inverse_dc::<N>(level, scale, 8);
        for sample in prediction.iter_mut().flatten() {
            *sample = (*sample + correction).clamp(0,255);
        }
    }
    let error = guard_prepared_prediction(&source, &prediction, component != 0, component, decision, remaining, output)?;
    Some((error, level))
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn try_dc_merge(&self, xy: [usize; 2], side: usize, q: Quantization, old: &TemporalUnit) -> Option<TemporalUnit> {
        let policy = self.dc_merge?.motion;
        if !self.bidirectional || self.neutral_chroma || self.b_weight != 8 || !old.coded() || !matches!(side, 8|16|32) {
            return None;
        }
        let before = old.cost - old.errors.iter().sum::<i64>();
        if before <= q.lambda * 8 { return None; }
        let motions = self.b_spatial_merge(xy, side)?;
        DcMergeTrace::note(side, false);
        let mut best: Option<TemporalUnit> = None;
        for (index, motion) in motions.into_iter().take(self.b_merge_count).enumerate() {
            if index != 0 && motion == motions[0] { continue; }
            let past = PastMotion::default();
            let Some((reference, predictions)) = self.inter_prediction_for_motion(xy, side, past, motion) else { continue; };
            let decision = SameMotionDecision { policy, old, predictions, rate_units: 0, rate_gain: before,
                cost_ceiling: best.as_ref().map_or(old.cost, |p| p.cost) };
            let Some((samples, errors, levels)) = self.guard_dc_merge(reference, xy, side, q, &decision) else { continue; };
            if levels == [0; 3] { continue; }
            // Charge for a coded merge and the DC levels still to signal.
            let bits = 5 + index as i64 + levels.into_iter().filter(|&level| level != 0)
                .map(|level| 3 + 2 * i64::from((level.unsigned_abs()+1).ilog2())).sum::<i64>();
            let payment = q.lambda * bits;
            let additional = errors.into_iter().zip(old.errors).enumerate()
                .map(|(c,(trial,previous))| (trial-previous).max(0) * if c == 0 { 2 } else { 1 }).sum::<i64>();
            let cost = payment + errors.iter().sum::<i64>();
            if payment >= before || additional * 100 > (before-payment)*policy.rate_percent || cost >= decision.cost_ceiling {
                continue;
            }
            let mut unit = past_skip(past, samples, errors, cost);
            unit.vector = motion.vectors[0];
            unit.future = motion.vectors[1];
            unit.lists = motion.lists;
            unit.b_indices = motion.indices;
            for (component, block) in unit.blocks.iter_mut().enumerate() {
                block.coefficients = dc_coefficients(side >> usize::from(component != 0), levels[component]);
            }
            best = Some(unit);
        }
        if best.is_some() { DcMergeTrace::note(side, true); }
        best
    }

    pub(super) fn guard_dc_merge(&self, reference: &Reference, [x,y]: [usize; 2], side: usize, q: Quantization,
                      decision: &SameMotionDecision<'_>) -> Option<([Vec<u8>; 3], [i64; 3], [i32; 3])> {
        let mut luma = [0; CTU*CTU];
        let mut cb = [0; CTU*CTU/4];
        let mut cr = [0; CTU*CTU/4];
        let area = side*side;
        let mut output = [&mut luma[..area], &mut cb[..area/4], &mut cr[..area/4]];
        let mut remaining = decision.rate_gain * decision.policy.rate_percent / 100;
        let mut errors = [0; 3];
        let mut levels = [0; 3];
        for (component, samples) in output.iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let side = side >> shift;
            let xy = [x>>shift,y>>shift];
            let plane = &self.planes[component];
            let pixels = &reference.planes[component];
            let scale = q.scale[component];
            macro_rules! try_plane {
                ($n:literal) => { prepare_dc_plane::<$n, _>(plane,pixels,xy,component,scale,decision,remaining,samples) };
            }
            let (error,level) = match side { 4 => try_plane!(4), 8 => try_plane!(8),
                16 => try_plane!(16), 32 => try_plane!(32), _ => None }?;
            remaining -= (error - decision.old.errors[component]).max(0) * if component == 0 { 2 } else { 1 };
            errors[component] = error;
            levels[component] = level;
        }
        Some((output.map(|plane| plane.to_vec()), errors, levels))
    }
}
