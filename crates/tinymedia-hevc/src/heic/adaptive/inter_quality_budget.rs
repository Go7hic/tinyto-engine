use super::*;

use std::{cell::OnceCell, collections::HashMap, sync::OnceLock};

pub(super) struct PictureQualityBudget {
    pub(super) role: u8,
    pub(super) poc: u8,
    pub(super) trace: bool,
    pub(super) trees: bool,
    pub(super) steps: Vec<i8>,
    pub(super) replay: Option<&'static PartitionReplayFrame>,
    pub(super) plan: &'static HashMap<[u16; 3], [i8; 2]>,
    pub(super) online: Option<QualityCredits>,
}

#[derive(Clone, Copy)]
pub(super) struct OnlineQuality {
    pub(super) allowance: [i64; 3],
    pub(super) worst_tile: i64,
    pub(super) rate_percent: i64,
    pub(super) allow_motion: bool,
    pub(super) minimum_rate: i64,
}

impl OnlineQuality {
    pub(super) fn read(value: &str) -> Option<Self> {
        let mut fields = value.split(',');
        let mut next = |max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(0, max));
        Some(Self {
            allowance: [next(200)?, next(200)?, next(200)?],
            worst_tile: next(50_000)?,
            rate_percent: next(400)?.max(1),
            allow_motion: next(1)? == 1,
            minimum_rate: next(2048)?,
        })
    }
}

pub(super) struct BudgetOverride {
    pub(super) online: Option<OnlineQuality>,
    pub(super) steps: Option<Vec<i8>>,
}

pub(super) fn read_budget_steps(value: &str) -> Vec<i8> {
    value.split(',').filter_map(|step| step.parse::<i8>().ok())
        .filter(|step| (-4..=6).contains(step)).collect()
}

pub(super) fn disposable_budget_override(poc: u8) -> Option<&'static BudgetOverride> {
    static OVERRIDES: OnceLock<HashMap<u8, BudgetOverride>> = OnceLock::new();
    OVERRIDES.get_or_init(|| {
        let Ok(value) = crate::preset::tuning_var("R271_DISPOSABLE_BUDGET") else { return HashMap::new(); };
        value.split(';').map(|entry| {
            let (picture, settings) = entry.split_once(':').expect("budget override picture");
            let (online, steps) = settings.split_once(':').expect("budget override settings");
            let picture = picture.parse::<u8>().expect("budget picture number");
            let online = (!online.is_empty()).then(|| OnlineQuality::read(online).expect("online budget"));
            let steps = (!steps.is_empty()).then(|| read_budget_steps(steps));
            (picture, BudgetOverride { online, steps })
        }).collect()
    }).get(&poc)
}

#[cfg(r354_local_budget)]
pub(super) fn exact_budget_bounds() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R354_BUDGET_BOUNDS").as_deref() == Ok("1"))
}

#[cfg(r354_local_budget)]
pub(super) fn reference_budget_enabled(poc: u8) -> bool {
    (&crate::scoped_once!(Option<[bool; 256]>, || {
        let value = crate::preset::tuning_var("R354_BUDGET_REFERENCE_PICTURES").ok()?;
        let mut positions = [false; 256];
        for entry in value.split(',') {
            positions[usize::from(entry.parse::<u8>().ok()?)] = true;
        }
        Some(positions)
    })).as_ref().is_none_or(|positions| positions[usize::from(poc)])
}

#[cfg(r354_local_budget)]
pub(super) struct BudgetLumaLimit {
    pub(super) remaining: i64,
    pub(super) worst_tile: i64,
    pub(super) rejected: bool,
}

#[cfg(r354_local_budget)]
impl BudgetLumaLimit {
    pub(super) fn permits(&mut self, error: i64, worst: i64) -> bool {
        self.remaining -= error;
        self.rejected = self.remaining < 0 || worst > self.worst_tile;
        !self.rejected
    }
}

pub(super) struct QualityCredits {
    pub(super) policy: OnlineQuality,
    pub(super) used: [i64; 5],
    pub(super) saved: i64,
    pub(super) width: usize,
    pub(super) low_pass: Option<i64>,
}

impl QualityCredits {
    pub(super) fn ceilings(&self, xy: [usize; 2]) -> [i64; 5] {
        let progress = (xy[1] * self.width + (xy[0] + CTU) * CTU) as i64;
        let [y, c, structure] = self.policy.allowance;
        [progress * y / 1000, progress * c / 4000, progress * c / 4000, progress * structure / 64,
            self.low_pass.map_or(i64::MAX, |limit| progress * limit / 1000)]
    }

    pub(super) fn permits_luma(&self, xy: [usize; 2], error: i64, structure: i64, worst: i64, low_pass: i64) -> bool {
        let [y, _, _, texture, scaled] = self.ceilings(xy);
        worst <= self.policy.worst_tile && self.used[0] + error <= y
            && self.used[3] + structure <= texture && self.used[4] + low_pass <= scaled
    }

    pub(super) fn value(&self, xy: [usize; 2], saved: i64, loss: [i64; 5], worst: i64, lambda: i64) -> Option<i64> {
        let ceilings = self.ceilings(xy);
        if worst > self.policy.worst_tile || self.saved + saved < -8
            || loss.iter().zip(self.used).zip(ceilings).any(|((&loss, used), limit)| loss + used > limit)
        {
            return None;
        }
        let [dy, cb, cr, structure, low_pass] = loss;
        let value = saved * lambda * self.policy.rate_percent / 100
            - (2 * dy + cb + cr + structure / 32 + low_pass);
        (value > 0).then_some(value)
    }

    pub(super) fn record(&mut self, saved: i64, loss: [i64; 5]) {
        for (used, loss) in self.used.iter_mut().zip(loss) {
            *used += loss;
        }
        self.saved += saved;
    }
}

pub(super) fn quantization_low_pass_budget(role: u8) -> Option<i64> {
    static ANCHOR: OnceLock<Option<i64>> = OnceLock::new();
    static LEAF: OnceLock<Option<i64>> = OnceLock::new();
    let (limit, name) = match role {
        2 => (&ANCHOR, "R298_ANCHOR_LOW_PASS"),
        8 => (&LEAF, "R297_LOWPASS_BUDGET"),
        _ => return None,
    };
    *limit.get_or_init(|| crate::preset::tuning_var(name).ok()
        .and_then(|raw| raw.parse::<i64>().ok()).filter(|limit| (0..=100).contains(limit)))
}

impl PictureQualityBudget {
    #[cfg(r354_local_budget)]
    pub(super) fn note_choice(&self, xy: [usize; 2], qp: u8, trial_qp: u8, saved: i64, loss: [i64; 5], split: bool) {
        if crate::scoped_once!(bool, || crate::preset::tuning_var("R354_BUDGET_DECISIONS").as_deref() == Ok("1")) {
            let [x, y] = xy;
            let [luma, cb, cr, structure, low_pass] = loss;
            eprintln!("R354_DECISION\t{}\t{}\t{x}\t{y}\t{}\t{qp}\t{trial_qp}\t{saved}\t{luma}\t{cb}\t{cr}\t{structure}\t{low_pass}",
                self.poc, self.role, u8::from(split));
        }
    }

    pub(super) fn for_role(role: u8, poc: u8, [width, _height]: [usize; 2]) -> Option<Self> {
        static MOTION: OnceLock<Vec<PartitionReplayFrame>> = OnceLock::new();
        if role & crate::scoped_once!(u8, || crate::preset::tuning_var("R145_BUDGET_ROLES")
            .ok().and_then(|s| s.parse::<u8>().ok()).unwrap_or(0) & 14) == 0
        {
            return None;
        }
        #[cfg(r354_local_budget)]
        if role & 6 != 0 && !reference_budget_enabled(poc) {
            return None;
        }
        let trace = crate::scoped_once!(bool, || crate::preset::tuning_var("R145_BUDGET_TRACE").as_deref() == Ok("1"));
        let trees = crate::scoped_once!(bool, || crate::preset::tuning_var("R145_BUDGET_TREES").as_deref() == Ok("1"));
        static PLAN: OnceLock<HashMap<[u16; 3], [i8; 2]>> = OnceLock::new();
        let plan = PLAN.get_or_init(|| {
            let Some(path) = crate::preset::tuning_var_os("R145_BUDGET_MAP") else { return HashMap::new(); };
            let map = std::fs::read_to_string(path).expect("read quality allocation");
            map.lines().map(|row| {
                let mut fields = row.split_ascii_whitespace();
                let location = std::array::from_fn(|_| fields.next().unwrap().parse::<u16>().unwrap());
                let choice = std::array::from_fn(|_| fields.next().unwrap().parse::<i8>().unwrap());
                assert!(fields.next().is_none() && (-4..=6).contains(&choice[1]));
                (location, choice)
            }).collect()
        });
        let picture_override = (role == 8).then(|| disposable_budget_override(poc)).flatten();
        let steps = picture_override
            .and_then(|settings| settings.steps.clone())
            .unwrap_or_else(|| {
                crate::scoped_once!(Vec<i8>, || read_budget_steps(&crate::preset::tuning_var("R145_BUDGET_STEPS")
                    .unwrap_or_else(|_| "-2,-1,1,2,4".into())))
            });
        let replay = MOTION.get_or_init(|| read_p_motion("R145_BUDGET_P_MOTION")).iter()
            .find(|frame| frame.poc == i32::from(poc));
        let anchor_online = (role == 2).then(|| crate::scoped_once!(Option<OnlineQuality>, || {
            OnlineQuality::read(&crate::preset::tuning_var("R298_ANCHOR_QUALITY").ok()?)
        })).flatten();
        let online = picture_override.and_then(|settings| settings.online).or(anchor_online).or_else(|| {
            crate::scoped_once!(Option<OnlineQuality>, || OnlineQuality::read(&crate::preset::tuning_var("R145_BUDGET_ONLINE").ok()?))
        }).map(|policy| QualityCredits { policy, used: [0; 5], saved: 0, width,
            low_pass: quantization_low_pass_budget(role) });
        #[cfg(r354_local_budget)]
        if !trace && plan.is_empty() && steps.iter().all(|&step| step == 0)
            && online.as_ref().is_none_or(|credit| !credit.policy.allow_motion)
        {
            return None;
        }
        (trace || !plan.is_empty() || online.is_some())
            .then_some(Self { role, poc, trace, trees, steps, replay, plan, online })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct BudgetMotion {
    pub(super) past: PastMotion,
    pub(super) between: BMotion,
}

impl BudgetMotion {
    pub(super) fn new(unit: &TemporalUnit) -> Self {
        Self { past: PastMotion { vector: unit.vector, older: unit.older }, between: unit.b_motion() }
    }
}

pub(super) struct BudgetPlane<const N: usize> {
    pub(super) source: [[i32; N]; N],
    pub(super) predicted: [[i32; N]; N],
    pub(super) transformed: OnceCell<Box<[[i64; N]; N]>>,
}

pub(super) fn reuse_budget_transforms() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R297_TRANSFORM_REUSE").as_deref() == Ok("1"))
}

impl<const N: usize> BudgetPlane<N> {
    pub(super) fn new(source: [[i32; N]; N], predicted: [[i32; N]; N]) -> Self {
        Self { source, predicted, transformed: OnceCell::new() }
    }

    pub(super) fn prediction_error(&self) -> i64 {
        self.source.iter().flatten().zip(self.predicted.iter().flatten())
            .map(|(&source, &prediction)| i64::from(source - prediction).pow(2)).sum()
    }

    pub(super) fn solve(
        &self, q: Quantization, component: usize, mut options: AdaptiveOptions,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) -> (Block, Vec<u8>, i64, i64) {
        let chroma = component != 0;
        options.scaling = options.video_scaling.list(false, chroma);
        options.residual_rate = options.residual_rate.map(|rate| rate.for_plane(chroma));
        let prepared = reuse_budget_transforms().then(|| self.transformed.get_or_init(|| {
            let residual = std::array::from_fn(|y| std::array::from_fn(|x| self.source[y][x] - self.predicted[y][x]));
            let mut transformed = Box::new([[0; N]; N]);
            transform::variant_transform(&residual, &mut transformed, Kind::Dct, 8);
            transformed
        }).as_ref());
        let result = solve_prepared_prediction(&self.source, &self.predicted, Scan::Diagonal, Kind::Dct, 8,
            options, q.scale[component], q.lambda, wrap, i64::MAX, prepared, i64::MAX)
            .expect("unbounded budget prediction");
        (result.block, result.reconstructed.into_iter().flatten().map(|n| n as u8).collect(),
            result.distortion, result.cost)
    }
}

pub(super) struct InterBudgetPlanes<const N: usize, const C: usize> {
    pub(super) y: BudgetPlane<N>,
    pub(super) cb: BudgetPlane<C>,
    pub(super) cr: BudgetPlane<C>,
}

impl<const N: usize, const C: usize> InterBudgetPlanes<N, C> {
    pub(super) fn solve(&self, q: Quantization, options: AdaptiveOptions, motion: BudgetMotion,
        yw: fn(CoeffBuf<N>) -> Coefficients,
        cw: fn(CoeffBuf<C>) -> Coefficients,
    ) -> TemporalUnit {
        let luma = self.y.solve(q, 0, options, yw);
        self.solve_from_luma(q, options, motion, luma, cw)
    }

    pub(super) fn solve_from_luma(&self, q: Quantization, options: AdaptiveOptions, motion: BudgetMotion,
        (y, ys, ye, yc): (Block, Vec<u8>, i64, i64),
        cw: fn(CoeffBuf<C>) -> Coefficients,
    ) -> TemporalUnit {
        let (cb, cbs, cbe, cbc) = self.cb.solve(q, 1, options, cw);
        let (cr, crs, cre, crc) = self.cr.solve(q, 2, options, cw);
        TemporalUnit {
            b_rectangles: None,
            vector: motion.past.vector, older: motion.past.older,
            future: motion.between.vectors[1], lists: motion.between.lists, b_indices: motion.between.indices,
            blocks: [y, cb, cr], samples: [ys, cbs, crs], errors: [ye, cbe, cre], cost: yc+cbc+crc,
            partition: None, transform: None,
        }
    }
}

pub(super) fn luma_structure_loss<const N: usize>(source: &[[i32; N]; N], old: &[u8], new: &[u8]) -> [i64; 2] {
    if old == new { return [0; 2]; }
    let matrix = |samples: &[u8]| std::array::from_fn(|y| {
        std::array::from_fn(|x| i32::from(samples[y * N + x]))
    });
    let [old, new] = [matrix(old), matrix(new)];
    let (mut sum, mut worst) = (0, 0);
    for y in (0..N).step_by(8) {
        for x in (0..N).step_by(8) {
            let [s0,s1,s2,v0,v1,v2,c01,c02] = texture_stats([source, &old, &new], [x,y], 8);
            let s0=f64::from(s0);
            let v0=64.0 * f64::from(v0)-s0*s0;
            let ssim = |sum: i32, variance: i32, cross: i32| {
                let m = f64::from(sum);
                let c1 = 6.5025 * 64.0 * 64.0;
                let c2 = 58.5225 * 64.0 * 64.0;
                (2.0 * s0 * m + c1) / (s0*s0 + m*m + c1)
                    * (2.0 * (64.0*f64::from(cross) - s0*m) + c2)
                    / (v0 + 64.0*f64::from(variance) - m*m + c2)
            };
            let lost = ((ssim(s1, v1, c01) - ssim(s2, v2, c02))*1_000_000.0).round() as i64;
            sum += lost;
            worst = worst.max(lost);
        }
    }
    [sum, worst]
}

pub(super) fn luma_low_pass_loss<const N: usize>(source: &[[i32; N]; N], old: &[u8], new: &[u8]) -> i64 {
    let mut loss = 0;
    for y in (0..N).step_by(2) {
        for x in (0..N).step_by(2) {
            let (mut previous, mut changed) = (0i64, 0i64);
            for (yy, row) in source.iter().enumerate().skip(y).take(2) {
                for (xx, &sample) in row.iter().enumerate().skip(x).take(2) {
                    previous += i64::from(sample - i32::from(old[yy * N + xx]));
                    changed += i64::from(sample - i32::from(new[yy * N + xx]));
                }
            }
            loss += changed * changed - previous * previous;
        }
    }
    // Express the error of the averaged sample on the original pixel area.
    loss / 4
}

pub(super) fn dependent_luma_rate<const N: usize>(
    tiles: &DependentTiles, xy: [usize; 2], original: &[u8], trial: &[u8],
) -> i64 {
    let raster = |pixels: &[u8]| {
        std::array::from_fn::<_, N, _>(|y| std::array::from_fn::<_, N, _>(|x| i32::from(pixels[y * N + x])))
    };
    tiles.savings(xy, &raster(original), &raster(trial))
}

#[cfg(test)]
#[test]
fn low_pass_budget_detects_luma_drift_with_identical_sample_error() {
    let source = [[100; 4]; 4];
    let alternating = std::array::from_fn::<_, 16, _>(|i| if i % 2 == 0 { 101 } else { 99 });
    let biased = [101; 16];
    assert_eq!(luma_low_pass_loss(&source, &alternating, &biased), 16);
    assert_eq!(luma_low_pass_loss(&source, &biased, &alternating), -16);
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn budget_plane<const N: usize>(
        &self, xy: [usize; 2], component: usize, reference: &Reference,
        prediction: &GuardedPrediction<'_>,
    ) -> BudgetPlane<N> {
        let xy = xy.map(|v| v >> usize::from(component != 0));
        let plane = &self.planes[component];
        BudgetPlane::new(plane.source_block::<N>(xy[0], xy[1]),
            reconstruct_inter_prediction(plane, &reference.planes[component], xy, component, prediction))
    }

    pub(super) fn budget_planes<const N: usize, const C: usize>(
        &self, xy: [usize; 2], motion: BudgetMotion,
    ) -> Option<InterBudgetPlanes<N, C>> {
        let (reference, predict) = self.inter_prediction_for_motion(xy, N, motion.past, motion.between)?;
        Some(InterBudgetPlanes {
            y: self.budget_plane(xy, 0, reference, &predict),
            cb: self.budget_plane(xy, 1, reference, &predict),
            cr: self.budget_plane(xy, 2, reference, &predict),
        })
    }

    pub(super) fn budget_motions(&self, xy: [usize; 2], motion: BudgetMotion,
        replay: Option<&PartitionReplayFrame>) -> Vec<BudgetMotion>
    {
        let mut motions = vec![motion];
        if self.bi.is_some() {
            for lists in [1, 2, 3] {
                if lists != motion.between.lists {
                    let mut between = BMotion { lists, ..motion.between };
                    for list in 0..2 {
                        if !between.uses(list) {
                            between.indices[list] = 0;
                            between.vectors[list] = Vector::ZERO;
                        }
                    }
                    let past = PastMotion { vector: between.vectors[0], older: false };
                    motions.push(BudgetMotion { past, between });
                }
            }
        } else if let Some(field) = replay.filter(|field| xy[0] + CTU <= field.width && xy[1] + CTU <= field.height) {
            let past = field.poc - self.p_distances[usize::from(motion.past.older)];
            for vector in field.matching_vectors(xy, CTU, past) {
                if vector != motion.past.vector {
                    motions.push(BudgetMotion { past: PastMotion { vector, ..motion.past }, ..motion });
                }
            }
        }
        motions
    }

    pub(super) fn exchange_inter_quality(
        &mut self, tree: &mut Tree, xy: [usize; 2], [qp, previous_qp]: [u8; 2], q: Quantization,
        contexts: &Contexts, range: u16, budget: &mut PictureQualityBudget,
        groups: &mut Option<QpGroups<u8>>, dependents: Option<&DependentTiles>,
    ) -> Option<(u8, Quantization)> {
        if budget.trees && matches!(tree, Tree::Split(_)) {
            return self.exchange_tree_quality(tree, xy, [qp, previous_qp], q, contexts, range, budget, groups, dependents);
        }
        let Tree::Temporal(unit) = tree else { return None; };
        if !unit.coded() || unit.partition.is_some() || unit.transform.is_some() {
            return None;
        }
        let address = [u16::from(budget.poc), xy[0] as u16, xy[1] as u16];
        let requested = budget.plan.get(&address).copied();
        if !budget.trace && requested.is_none() && budget.online.is_none() {
            return None;
        }
        let motion = BudgetMotion::new(unit);
        let errors = unit.errors;
        #[cfg(not(r348_budget_reuse))]
        let old_pixels = unit.samples[0].clone();
        let delta = |trial: u8| Some(i32::from(trial) - i32::from(previous_qp));
        let original_bits = contexts.count_inter_tree(range, self, xy, CTU, tree, delta(qp));
        if !budget.trace && budget.online.as_ref().is_some_and(|credit| original_bits < credit.policy.minimum_rate) {
            return None;
        }
        #[cfg(r348_budget_reuse)]
        let old_pixels = {
            // CABAC counting has finished borrowing the tree mutably.
            let Tree::Temporal(unit) = &*tree else { unreachable!() };
            unit.samples[0].as_slice()
        };
        let search_new_motion = budget.trace || requested.is_some_and(|[mode, _]| mode != 0)
            || budget.online.as_ref().is_some_and(|credit| credit.policy.allow_motion);
        let alternatives = search_new_motion.then(|| self.budget_motions(xy, motion, budget.replay));
        let motions = alternatives.as_deref().unwrap_or_else(|| std::slice::from_ref(&motion));
        let mut chosen = None;
        for (mode, &prediction) in motions.iter().enumerate() {
            let online_mode = budget.online.as_ref().is_some_and(|credit| mode == 0 || credit.policy.allow_motion);
            if !budget.trace && !online_mode && requested.is_none_or(|[m, _]| m as usize != mode) {
                continue;
            }
            let Some(planes) = self.budget_planes::<CTU, {CTU / 2}>(xy, prediction) else { continue; };
            let prediction_error = if budget.trace { planes.y.prediction_error() } else { 0 };
            for step in std::iter::once(0).chain(budget.steps.iter().copied()) {
                if mode == 0 && step == 0 {
                    if budget.trace {
                        eprintln!("R145_BASE\t{}\t{}\t{}\t{}\t{}\t{qp}\t{original_bits}\t{prediction_error}\t{}\t{}\t{}",
                            budget.poc,budget.role,xy[0],xy[1],mode,errors[0],errors[1],errors[2]);
                    }
                    continue;
                }
                if mode != 0 && ![0, 2].contains(&step)
                    || !budget.trace && !online_mode && requested != Some([mode as i8, step])
                {
                    continue;
                }
                let trial_qp = qp.saturating_add_signed(step).min(51);
                if trial_qp == qp && step != 0 { continue; }
                let trial_q = Quantization { lambda: q.lambda, ..Quantization::new(trial_qp, 8, self.options.picture) };
                let luma = planes.y.solve(trial_q, 0, self.options, Coefficients::N32);
                #[cfg(r354_local_budget)]
                if exact_budget_bounds() && !budget.trace && requested != Some([mode as i8, step])
                    && budget.online.as_ref().is_some_and(|credit| credit.used[0] + luma.2 - errors[0] > credit.ceilings(xy)[0])
                {
                    continue;
                }
                let low_pass = if budget.online.as_ref().is_some_and(|credit| credit.low_pass.is_some()) {
                    luma_low_pass_loss(&planes.y.source, &old_pixels, &luma.1)
                } else { 0 };
                let [structure, worst] = luma_structure_loss(&planes.y.source, &old_pixels, &luma.1);
                if !budget.trace && requested != Some([mode as i8, step])
                    && budget.online.as_ref().is_some_and(|credit| {
                        !credit.permits_luma(xy, luma.2 - errors[0], structure, worst, low_pass)
                    })
                {
                    continue;
                }
                let future = dependents.map_or(0, |tiles| dependent_luma_rate::<CTU>(tiles, xy, &old_pixels, &luma.1));
                let unit = planes.solve_from_luma(trial_q, self.options, prediction, luma, Coefficients::N16);
                let error = std::array::from_fn::<_, 3, _>(|i| unit.errors[i] - errors[i]);
                let mut trial = Tree::Temporal(Box::new(unit));
                let bits = contexts.count_inter_tree(range, self, xy, CTU, &mut trial, delta(trial_qp));
                let saved = original_bits - bits + future.div_euclid(256);
                let loss = [error[0], error[1], error[2], structure, low_pass];
                if budget.trace {
                    eprintln!("R145_CHOICE\t{}\t{}\t{}\t{}\t{mode}\t{step}\t{saved}\t{prediction_error}\t{}\t{}\t{}\t{structure}\t{worst}",
                        budget.poc,budget.role,xy[0],xy[1],error[0],error[1],error[2]);
                }
                if budget.trace && dependents.is_some() {
                    eprintln!("R298_ANCHOR_RATE\t{}\t{}\t{}\t{step}\t{}\t{future}",
                        budget.poc, xy[0], xy[1], original_bits - bits);
                }
                let value = if requested == Some([mode as i8, step]) { Some(i64::MAX) }
                    else { budget.online.as_ref().and_then(|credit| credit.value(xy, saved, loss, worst, q.lambda)) };
                if let Some(value) = value.filter(|&v| chosen.as_ref().is_none_or(|&(_, _, _, _, _, previous)| v > previous)) {
                    chosen = Some((trial, trial_qp, trial_q, saved, loss, value));
                }
            }
        }
        let (trial, trial_qp, trial_q, saved, loss, _) = chosen?;
        #[cfg(r354_local_budget)]
        budget.note_choice(xy, qp, trial_qp, saved, loss, false);
        if let Some(credit) = &mut budget.online {
            credit.record(saved, loss);
        }
        let Tree::Temporal(unit) = &trial else { unreachable!(); };
        self.write_inter_neighbours(xy, CTU, Some(unit));
        *tree = trial;
        Some((trial_qp, trial_q))
    }
}

#[derive(Default)]
pub(super) struct TreeQualityChange<'a> {
    pub(super) baseline: [i64; 3],
    pub(super) errors: [i64; 3],
    pub(super) prediction: i64,
    pub(super) luma_structure: i64,
    pub(super) worst_tile: i64,
    pub(super) coded_leaves: usize,
    pub(super) low_pass: i64,
    pub(super) measure_low_pass: bool,
    pub(super) trace: bool,
    pub(super) dependents: Option<&'a DependentTiles>,
    pub(super) future_rate: i64,
    #[cfg(r354_local_budget)]
    pub(super) luma_limit: Option<BudgetLumaLimit>,
}

pub(super) enum CachedBudgetPlanes {
    Small(Box<InterBudgetPlanes<8, 4>>),
    Large(Box<InterBudgetPlanes<16, 8>>),
}

pub(super) type BudgetTreeCache = [Option<CachedBudgetPlanes>; (CTU / MIN_CU) * (CTU / MIN_CU)];

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn exchange_tree_quality(
        &mut self, tree: &mut Tree, xy: [usize; 2], [qp, previous_qp]: [u8; 2], q: Quantization,
        contexts: &Contexts, range: u16, budget: &mut PictureQualityBudget,
        groups: &mut Option<QpGroups<u8>>, dependents: Option<&DependentTiles>,
    ) -> Option<(u8, Quantization)> {
        let address = [u16::from(budget.poc), xy[0] as u16, xy[1] as u16];
        let requested = budget.plan.get(&address).filter(|entry| entry[0] == 0).map(|entry| entry[1]);
        if !budget.trace && requested.is_none() && budget.online.is_none() {
            return None;
        }
        #[cfg(r348_budget_reuse)]
        if fixed_budget_tree(tree) != Some(true) {
            return None;
        }
        #[cfg(not(r348_budget_reuse))]
        if !fixed_inter_tree(tree) || !has_coded_inter_leaf(tree) {
            return None;
        }
        let bits = |tree: &mut Tree, base_qp: u8, targets: Option<QpGroups<u8>>| {
            if let Some(targets) = targets {
                let mut a = contexts.snapshot_inter_tree(xy, CTU);
                let mut counter = Cabac::counter(range);
                let mut last_qp = previous_qp;
                a.quantized_ctu(&mut counter, self, tree, xy, targets, base_qp, &mut last_qp, None, None);
                counter.rounded_bits(range)
            } else {
                let delta = Some(i32::from(base_qp)-i32::from(previous_qp));
                contexts.count_inter_tree(range, self, xy, CTU, tree, delta)
            }
        };
        let original_bits = bits(tree, qp, *groups);
        if !budget.trace && budget.online.as_ref().is_some_and(|credit| original_bits < credit.policy.minimum_rate) {
            return None;
        }
        let mut chosen = None;
        let mut first = true;
        let mut cache = (reuse_budget_transforms() && budget.steps.len() > 1).then(|| std::array::from_fn(|_| None));
        let measure_low_pass = budget.online.as_ref().is_some_and(|credit| credit.low_pass.is_some());
        #[cfg(r354_local_budget)]
        let luma_limit = (exact_budget_bounds() && !budget.trace).then(|| budget.online.as_ref()).flatten()
            .map(|credit| (budget_tree_luma_error(tree) + credit.ceilings(xy)[0] - credit.used[0], credit.policy.worst_tile));
        for &step in &budget.steps {
            if !budget.trace && budget.online.is_none() && Some(step) != requested {
                continue;
            }
            let trial_qp = qp.saturating_add_signed(step).min(51);
            if trial_qp == qp { continue; }
            let trial_q = Quantization { lambda: q.lambda, ..Quantization::new(trial_qp, 8, self.options.picture) };
            let targets = groups.map(|values| values.map(|v| v.saturating_add_signed(step).min(51)));
            let group_scales = targets.map(|qps| qps.map(|v| Quantization {
                lambda: q.lambda, ..Quantization::new(v, 8, self.options.picture)
            }));
            let mut quality = TreeQualityChange {
                measure_low_pass,
                trace: budget.trace,
                dependents,
                #[cfg(r354_local_budget)]
                luma_limit: luma_limit.filter(|_| requested != Some(step)).map(|(remaining, worst_tile)| {
                    BudgetLumaLimit { remaining, worst_tile, rejected: false }
                }),
                ..TreeQualityChange::default()
            };
            let trial = self.rebuild_inter_tree(tree, xy, CTU, trial_q, &mut quality, group_scales.as_ref(), &mut cache);
            #[cfg(r354_local_budget)]
            if quality.luma_limit.is_some_and(|limit| limit.rejected) {
                debug_assert!(trial.is_none());
                continue;
            }
            let mut trial = trial?;
            if quality.coded_leaves == 0 {
                return None;
            }
            let [y, cb, cr] = quality.errors;
            if !budget.trace && requested != Some(step) && budget.online.as_ref().is_some_and(|credit| {
                !credit.permits_luma(xy, y, quality.luma_structure, quality.worst_tile, quality.low_pass)
            }) {
                continue;
            }
            let local_saved = original_bits - bits(&mut trial, trial_qp, targets);
            let saved = local_saved + quality.future_rate.div_euclid(256);
            let loss = [y, cb, cr, quality.luma_structure, quality.low_pass];
            if budget.trace {
                if first {
                    eprintln!("R145_BASE\t{}\t{}\t{}\t{}\t0\t{qp}\t{original_bits}\t{}\t{}\t{}\t{}",
                        budget.poc,budget.role,xy[0],xy[1],quality.prediction,
                        quality.baseline[0],quality.baseline[1],quality.baseline[2]);
                    first = false;
                }
                eprintln!("R145_CHOICE\t{}\t{}\t{}\t{}\t0\t{step}\t{saved}\t{}\t{}\t{}\t{}\t{}\t{}",
                    budget.poc,budget.role,xy[0],xy[1],quality.prediction,
                    quality.errors[0],quality.errors[1],quality.errors[2],
                    quality.luma_structure,quality.worst_tile);
                if dependents.is_some() {
                    eprintln!("R298_ANCHOR_RATE\t{}\t{}\t{}\t{step}\t{local_saved}\t{}",
                        budget.poc, xy[0], xy[1], quality.future_rate);
                }
            }
            let value = if requested == Some(step) { Some(i64::MAX) }
                else { budget.online.as_ref().and_then(|credit| credit.value(xy, saved, loss, quality.worst_tile, q.lambda)) };
            if let Some(value) = value.filter(|&v| chosen.as_ref().is_none_or(|&(_, _, _, _, _, previous, _)| v > previous)) {
                chosen = Some((trial, trial_qp, trial_q, saved, loss, value, targets));
            }
        }
        let (trial, chosen_qp, chosen_q, saved, loss, _, targets) = chosen?;
        #[cfg(r354_local_budget)]
        budget.note_choice(xy, qp, chosen_qp, saved, loss, true);
        if let Some(credit) = &mut budget.online {
            credit.record(saved, loss);
        }
        self.write_budget_tree(&trial, xy, CTU);
        *tree = trial;
        *groups = targets;
        Some((chosen_qp, chosen_q))
    }

    pub(super) fn rebuild_inter_tree(
        &self, tree: &Tree, xy: [usize; 2], side: usize, q: Quantization,
        quality: &mut TreeQualityChange<'_>, groups: Option<&QpGroups<Quantization>>, cache: &mut Option<BudgetTreeCache>,
    ) -> Option<Tree> {
        match tree {
            Tree::Copy(shift) => Some(Tree::Copy(*shift)),
            Tree::Split(nodes) => {
                let mut children = [None, None, None, None];
                let half = side / 2;
                for ((dx, dy), (original, target)) in CHILDREN.into_iter().zip(nodes.iter().zip(&mut children)) {
                    if let Some(original) = original {
                        let pos = [xy[0] + dx * half, xy[1] + dy * half];
                        let child_groups = groups.filter(|scales| side > scales.side());
                        let child_q = child_groups.map_or(q, |scales| scales.at(pos));
                        *target = Some(Box::new(self.rebuild_inter_tree(
                            original, pos, half, child_q, quality, child_groups, cache,
                        )?));
                    }
                }
                Some(Tree::Split(children))
            }
            Tree::Temporal(original) => {
                let motion = BudgetMotion::new(original);
                macro_rules! solve {
                    ($size:literal, $y:ident, $c:ident, $variant:ident) => {{
                        let uncached;
                        let prepare = || self.budget_planes::<$size, {$size / 2}>(xy, motion);
                        let planes = if let Some(entries) = cache {
                            let [x, y] = xy.map(|pos| pos % CTU / MIN_CU);
                            let cell = &mut entries[x + y * (CTU / MIN_CU)];
                            if cell.is_none() {
                                *cell = Some(CachedBudgetPlanes::$variant(Box::new(prepare()?)));
                            }
                            let Some(CachedBudgetPlanes::$variant(planes)) = cell.as_ref() else { unreachable!(); };
                            &**planes
                        } else {
                            uncached = prepare()?;
                            &uncached
                        };
                        let luma = planes.y.solve(q, 0, self.options, Coefficients::$y);
                        #[cfg(r354_local_budget)]
                        if quality.luma_limit.as_mut().is_some_and(|limit| !limit.permits(luma.2, 0)) {
                            return None;
                        }
                        let [structure, worst] = luma_structure_loss(&planes.y.source, &original.samples[0], &luma.1);
                        #[cfg(r354_local_budget)]
                        if quality.luma_limit.as_mut().is_some_and(|limit| !limit.permits(0, worst)) {
                            return None;
                        }
                        let trial = planes.solve_from_luma(q, self.options, motion, luma, Coefficients::$c);
                        if let Some(tiles) = quality.dependents {
                            quality.future_rate += dependent_luma_rate::<$size>(tiles, xy, &original.samples[0], &trial.samples[0]);
                        }
                        if quality.measure_low_pass {
                            quality.low_pass += luma_low_pass_loss(&planes.y.source, &original.samples[0], &trial.samples[0]);
                        }
                        if quality.trace {
                            quality.prediction += planes.y.prediction_error();
                        }
                        quality.luma_structure += structure;
                        quality.worst_tile = quality.worst_tile.max(worst);
                        for component in 0..3 {
                            quality.errors[component] += trial.errors[component] - original.errors[component];
                            quality.baseline[component] += original.errors[component];
                        }
                        quality.coded_leaves += usize::from(original.coded());
                        trial
                    }};
                }
                let trial = match side {
                    16 => solve!(16, N16, N8, Large),
                    8 => solve!(8, N8, N4, Small),
                    _ => unreachable!(),
                };
                Some(Tree::Temporal(Box::new(trial)))
            }
            _ => None,
        }
    }

    pub(super) fn write_budget_tree(&mut self, tree: &Tree, xy: [usize; 2], side: usize) {
        match tree {
            Tree::Split(nodes) => {
                let half = side / 2;
                for ((dx,dy), child) in CHILDREN.into_iter().zip(nodes) {
                    if let Some(child) = child {
                        self.write_budget_tree(child, [xy[0] + dx * half, xy[1] + dy * half], half);
                    }
                }
            }
            Tree::Temporal(unit) => self.write_inter_neighbours(xy, side, Some(unit)),
            _ => {}
        }
    }
}

pub(super) fn fixed_inter_tree(tree: &Tree) -> bool {
    match tree {
        Tree::Split(children) => children.iter().flatten().all(|child| fixed_inter_tree(child)),
        Tree::Copy(_) => true,
        Tree::Temporal(unit) => unit.partition.is_none() && unit.transform.is_none(),
        _ => false,
    }
}

#[cfg(r348_budget_reuse)]
pub(super) fn fixed_budget_tree(tree: &Tree) -> Option<bool> {
    match tree {
        Tree::Split(children) => children.iter().flatten().try_fold(false, |coded, child| {
            // Every child must allow a fixed-motion rebuild, including after
            // finding a child that carries coefficients.
            Some(fixed_budget_tree(child)? || coded)
        }),
        Tree::Copy(_) => Some(false),
        Tree::Temporal(unit) if unit.partition.is_none() && unit.transform.is_none() => Some(unit.coded()),
        _ => None,
    }
}

pub(super) fn has_coded_inter_leaf(tree: &Tree) -> bool {
    match tree {
        Tree::Split(children) => children.iter().flatten().any(|child| has_coded_inter_leaf(child)),
        Tree::Temporal(unit) => unit.coded(),
        _ => false,
    }
}

#[cfg(r354_local_budget)]
pub(super) fn budget_tree_luma_error(tree: &Tree) -> i64 {
    match tree {
        Tree::Split(children) => children.iter().flatten().map(|node| budget_tree_luma_error(node)).sum(),
        Tree::Temporal(unit) => unit.errors[0],
        _ => 0,
    }
}

#[cfg(all(test, r354_local_budget))]
#[test]
fn split_budget_bound_only_rejects_unrecoverable_luma_or_tile_loss() {
    let mut limit = BudgetLumaLimit { remaining: 120, worst_tile: 50, rejected: false };
    assert!(limit.permits(60, 50));
    assert!(limit.permits(60, 20));
    assert!(limit.permits(0, 0));
    assert!(!limit.permits(1, 0));
    assert!(limit.rejected);
    let mut limit = BudgetLumaLimit { remaining: 120, worst_tile: 50, rejected: false };
    assert!(!limit.permits(0, 51));
    assert!(limit.rejected);
}
