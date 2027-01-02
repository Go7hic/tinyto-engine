use super::*;

#[derive(Clone, Copy)]
pub(super) struct ResidualSnapshot {
    pub(super) contexts: [ResidualContexts; 2],
    pub(super) range: u16,
}

#[derive(Clone, Copy)]
pub(super) struct ResidualFrame {
    pub(super) qp: u8,
    pub(super) role: u8,
    pub(super) poc: u8,
    pub(super) hide_signs: bool,
    pub(super) trace: bool,
    pub(super) confidence_mix: u8,
    #[cfg(r358_rate_replay)]
    pub(super) trace_or_replay: ResidualReplay,
    #[cfg(r358_rate_smooth)]
    pub(super) live_update_percent: u8,
    pub(super) snapshot: ResidualSnapshot,
}

std::thread_local! {
    pub(super) static RESIDUAL_FRAME: std::cell::RefCell<Option<ResidualFrame>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) struct ResidualFrameScope(pub(super) Option<ResidualFrame>);

impl ResidualFrameScope {
    pub(super) fn new(frame: ResidualFrame) -> Self {
        #[cfg(r358_live_dc)]
        clear_live_dc_rates();
        Self(RESIDUAL_FRAME.replace(Some(frame)))
    }

    pub(super) fn begin_ctu(&self, contexts: &[ResidualContexts; 2], range: u16, _xy: [usize; 2]) {
        #[cfg(r358_live_dc)]
        clear_live_dc_rates();
        RESIDUAL_FRAME.with_borrow_mut(|entry| {
            let frame = entry.as_mut().unwrap();
            #[cfg(r358_rate_smooth)]
            let previous = frame.snapshot.contexts;
            frame.snapshot = ResidualSnapshot { contexts: *contexts, range };
            if frame.confidence_mix != 0 {
                let cold = ResidualContexts::new(frame.qp, frame.hide_signs, frame.role != 1);
                frame.snapshot.contexts = contexts.map(|ctx| cold.blend_confidence(ctx, frame.confidence_mix));
            }
            #[cfg(r358_rate_smooth)]
            if frame.live_update_percent < 100 {
                for (slot, old) in frame.snapshot.contexts.iter_mut().zip(previous) {
                    *slot = old.blend_confidence(*slot, frame.live_update_percent);
                }
            }
            #[cfg(r358_rate_replay)]
            frame.trace_or_replay.apply(frame.poc, _xy, &mut frame.snapshot);
        });
    }
}

impl Drop for ResidualFrameScope {
    fn drop(&mut self) {
        #[cfg(r358_live_dc)]
        clear_live_dc_rates();
        RESIDUAL_FRAME.replace(self.0);
    }
}

pub(super) fn live_residual_mix(role: u8) -> u8 {
    let (roles, percent) = crate::scoped_once!((u8, u8), || {
        let parsed = crate::preset::tuning_var("R140_LIVE_RATE").ok().and_then(|value| {
            let (roles, percent) = value.split_once(',')?;
            Some((roles.parse::<u8>().ok()?, percent.parse::<u8>().ok()?.min(100)))
        });
        parsed.unwrap_or_default()
    });
    if roles & role != 0 { percent } else { 0 }
}

pub(super) fn residual_confidence_mix(role: u8) -> u8 {
    let (roles, percent) = crate::scoped_once!((u8, u8), || {
        crate::preset::tuning_var("R140_CONTEXT_MIX").ok().and_then(|value| {
            let (roles, percent) = value.split_once(',')?;
            Some((roles.parse::<u8>().ok()?, percent.parse::<u8>().ok()?.min(100)))
        }).unwrap_or_default()
    });
    if roles & role != 0 { percent } else { 0 }
}

pub(super) fn live_residual_seed(chroma: bool) -> Option<(ResidualContexts, u16)> {
    RESIDUAL_FRAME.with_borrow(|frame| {
        let snapshot = &frame.as_ref()?.snapshot;
        Some((snapshot.contexts[usize::from(chroma)], snapshot.range))
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ResidualGroupPolicy {
    pub(super) min_side: usize,
    pub(super) planes: u8,
    pub(super) strength: i64,
}

pub(super) fn residual_group_policy(role: u8) -> Option<ResidualGroupPolicy> {
    let (roles, policy) = (crate::scoped_once!(Option<(u8, ResidualGroupPolicy)>, || {
        let value = crate::preset::tuning_var("R140_GROUP_SEARCH").ok()?;
        let mut parts = value.split(',');
        let roles = parts.next()?.parse::<u8>().ok()?;
        let strength = parts.next()?.parse::<i64>().ok()?.clamp(1, 250);
        let min_side = parts.next()?.parse::<usize>().ok()?.clamp(8, 32);
        let planes = parts.next().and_then(|p| p.parse::<u8>().ok()).unwrap_or(1);
        Some((roles, ResidualGroupPolicy { min_side, planes, strength }))
    }))?;
    (roles & role != 0).then_some(policy)
}

pub(super) fn trace_residual_rates() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R140_RATE_TRACE").as_deref() == Ok("1"))
}

pub(super) fn count_residual<const N: usize>(
    mut contexts: ResidualContexts,
    range: u16,
    levels: &[[i32; N]; N],
    luma: bool,
    scan: Scan,
    skip: Option<bool>,
    only_dc: bool,
) -> i64 {
    let mut count = Cabac::counter(range);
    contexts.write_block(&mut count, levels, luma, scan, skip, only_dc);
    count.rounded_bits(range)
}

pub(super) fn trace_residual_written<const N: usize>(
    contexts: &ResidualContexts,
    range: u16,
    levels: &[[i32; N]; N],
    luma: bool,
    scan: Scan,
    skip: Option<bool>,
) {
    let Some(frame) = RESIDUAL_FRAME.with_borrow(|frame| *frame).filter(|frame| frame.trace) else {
        return;
    };
    let cold = ResidualContexts::new(frame.qp, frame.hide_signs, frame.role != 1);
    let component = usize::from(!luma);
    let warm = frame.snapshot.contexts[component];
    let initial = count_residual(cold, 384, levels, luma, scan, skip, false);
    let ctu = count_residual(warm, frame.snapshot.range, levels, luma, scan, skip, false);
    let live = count_residual(*contexts, range, levels, luma, scan, skip, false);
    eprintln!("R140_RATE\t{}\t{}\t{component}\t{N}\t{initial}\t{ctu}\t{live}", frame.poc, frame.role);
}



#[cfg(r358_rate_smooth)]
pub(super) fn residual_context_update(role: u8, final_pass: bool) -> u8 {
    if !final_pass { return 100; }
    (&crate::scoped_once!(Option<(u8, u8)>, || {
        let input = crate::preset::tuning_var("R358_RATE_SMOOTH").ok()?;
        let (roles, percent) = input.split_once(',')?;
        Some((roles.parse().ok()?, percent.parse::<u8>().ok()?.clamp(1, 100)))
    })).filter(|(mask, _)| mask & role != 0).map_or(100, |(_, percent)| percent)
}
