use super::*;

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn motion_b(&self, refs:[&Reference;2], [x,y]:[usize;2], side:usize,
                q:Quantization, old:&TemporalUnit, parent: Option<BMotion>, audit: Option<&BSearchAudit>) -> Option<TemporalUnit> {
        let luma=&self.planes[0];
        let step=(side/bsearch_grid()).max(1);
        let half=step/2;
        let step_count=side/step;
        let [metric,_]=bsearch_metric();
        let fast_satd = metric == 2 && (step_count == 4 || step_count == 8) && b_fixed_satd();
        let limited_satd = metric == 2 && (step_count == 4 || step_count == 8) && bounded_b_satd();
        // Source and candidate positions share the same fixed sampling grid.
        let mut source = [[0i32; 8];8];
        if cfg!(r175_b_grid_setup) && x + side <= luma.width && y + side <= luma.height {
            for (dest, dy) in source.iter_mut().zip((half..side).step_by(step)) {
                let at = (y + dy) * luma.width + x;
                for (value, sample) in dest.iter_mut().zip(luma.source[at + half..at + side].iter().step_by(step)) {
                    *value = (*sample).into();
                }
            }
        } else {
            for (j,dy) in (half..side).step_by(step).enumerate() {
                for (i,dx) in (half..side).step_by(step).enumerate() {
                    source[j][i]=luma.original(x+dx,y+dy);
                }
            }
        }
        let cache = (cache_b_prediction_grid() && metric == 2 && (step_count == 4 || step_count == 8))
            .then(|| std::cell::RefCell::new(Box::new([BGridCache::new(), BGridCache::new()])));
        let fewer_taps = simple_b_interpolation();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let neon_satd = limited_satd && matches!(step, 1 | 2 | 4) && neon_b_grid();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let neon_squared = metric == 1 && matches!(step_count, 4 | 8)
            && matches!(step, 1 | 2 | 4) && neon_b_grid();
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let neon_source = (neon_satd || neon_squared)
            .then(|| source.map(|row| row.map(|sample| sample as i16)));
        #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
        let compound_rows = (neon_satd && cache.is_none() && step_count == 8
            && crate::preset::hot_tuning().compound_rows())
            .then(|| {
                self.b_search_scratch.compound_rows.borrow_mut().reset();
                &self.b_search_scratch.compound_rows
            });
        let [motion_x, motion_y] = self.motion_position([x, y], false);
        let search_height = self.motion_height(false);
        let center = (motion_x + side <= luma.stride && motion_y + side <= search_height)
            .then_some((motion_x, motion_y, 0, 0, [16, 0, 0, 0]));
        let cached_refs_y = refs.map(|reference| self.motion_reference(reference).luma());
        let sampled_score = |references: [&Reference; 2], lists: u8, pair: [Vector; 2], cutoff: u32| -> Option<u32> {
            let main = std::ptr::eq(references[0], refs[0]) && std::ptr::eq(references[1], refs[1]);
            let refs_y = if main {
                cached_refs_y
            } else {
                references.map(|reference| self.motion_reference(reference).luma())
            };
            let prepare=|v:Vector| {
                if cfg!(r175_b_grid_setup) && v == Vector::ZERO {
                    return center;
                }
                let rx=motion_x.checked_add_signed(isize::from(v.x >> 2))?;
                let ry=motion_y.checked_add_signed(isize::from(v.y >> 2))?;
                let fx=i32::from(v.x & 3);
                let fy=i32::from(v.y & 3);
                let hx=usize::from(fx!=0);
                let hy=usize::from(fy!=0);
                if rx+side+hx>luma.stride || ry+side+hy>search_height {return None;}
                let [a,b,c,d]=[(4-fx)*(4-fy),fx*(4-fy),(4-fx)*fy,fx*fy];
                Some((rx,ry,hx,hy*luma.stride,[a,b,c,d]))
            };
            let (Some(a), Some(b)) = (prepare(pair[0]), prepare(pair[1])) else {
                return boundary_grid_score(&source, refs_y, [luma.stride, search_height],
                    [motion_x, motion_y], side, step, lists, pair, self.b_weight,
                    self.boundary_motion.margin, metric, cutoff);
            };
            let sample=|r,c,(rx,ry,hx,dy,[a,b,c0,d]):(usize,usize,usize,usize,[i32;4]),s:&[u8]| {
                let at=(ry+r)*luma.stride+rx+c;
                if fewer_taps {
                    match (hx != 0, dy != 0) {
                        (false, false) => return i32::from(s[at]) << 4,
                        (false, true) => return a * i32::from(s[at]) + c0 * i32::from(s[at + dy]),
                        (true, false) => return a * i32::from(s[at]) + b * i32::from(s[at + hx]),
                        (true, true) => {}
                    }
                }
                a*i32::from(s[at])+b*i32::from(s[at+hx])
                  +c0*i32::from(s[at+dy])+d*i32::from(s[at+dy+hx])
            };
            if let Some(cache) = cache.as_ref().filter(|_| main) {
                let mut grids = cache.borrow_mut();
                let [past, future] = &mut **grids;
                let build = |index: usize, prepared| {
                    let mut grid = [[0u16; 8]; 8];
                    for (y, row) in grid[..step_count].iter_mut().enumerate() {
                        for (x, value) in row[..step_count].iter_mut().enumerate() {
                            *value = sample(half + y * step, half + x * step, prepared, refs_y[index]) as u16;
                        }
                    }
                    grid
                };
                let past = (lists & 1 != 0).then(|| past.grid(pair[0], || build(0, a)));
                let future = (lists & 2 != 0).then(|| future.grid(pair[1], || build(1, b)));
                return Some(cached_b_satd(&source, past, future, self.b_weight, step_count));
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if neon_squared {
                return b_grid_neon::squared_score(neon_source.as_ref().unwrap(), refs_y,
                    luma.stride, [a, b], self.b_weight, lists, step, step_count, cutoff);
            }
            if limited_satd {
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                if let Some(source) = &neon_source {
                    #[cfg(r401_shared_grid_list)]
                    let alias = lists == 3 && pair[0] == pair[1] && std::ptr::eq(refs_y[0], refs_y[1]);
                    #[cfg(not(r401_shared_grid_list))]
                    let alias = false;
                    // Both legs interpolate the same samples when `alias` is true;
                    // their weights sum to 16, rounding identically to unit-weight L0.
                    let (prep_pair, eff_lists, eff_weight) = if alias {
                        ([a, a], 1, 8)
                    } else {
                        ([a, b], lists, self.b_weight)
                    };
                    #[cfg(r315_compound_rows)]
                    let mut rows_guard = (!alias && eff_lists == 3 && main)
                        .then(|| compound_rows.and_then(|rows| rows.try_borrow_mut().ok()))
                        .flatten();
                    #[cfg(r315_compound_rows)]
                    let cache_arg = rows_guard.as_deref_mut().map(|rows| {
                        let keys = pair.map(|v| u32::from(v.x as u16) | u32::from(v.y as u16) << 16);
                        (rows, keys)
                    });
                    #[cfg(not(r315_compound_rows))]
                    let cache_arg = None;
                    return b_grid_neon::score_with_cache(source, refs_y, luma.stride, prep_pair,
                        eff_weight, eff_lists, step, step_count, cutoff, cache_arg);
                }
                let past = |dy, dx| sample(dy, dx, a, refs_y[0]) * self.b_weight;
                let future = |dy, dx| sample(dy, dx, b, refs_y[1]) * (16 - self.b_weight);
                return match lists {
                    1 => bounded_grid_satd(&source, step, step_count, cutoff, |dy, dx| (past(dy, dx) + 64) >> 7),
                    2 => bounded_grid_satd(&source, step, step_count, cutoff, |dy, dx| (future(dy, dx) + 64) >> 7),
                    _ => bounded_grid_satd(&source, step, step_count, cutoff,
                        |dy, dx| (past(dy, dx) + future(dy, dx) + 128) >> 8),
                };
            }
            if fast_satd {
                let past = |dy, dx| sample(dy, dx, a, refs_y[0]) * self.b_weight;
                let future = |dy, dx| sample(dy, dx, b, refs_y[1]) * (16 - self.b_weight);
                return Some(match lists {
                    1 => fixed_grid_satd(&source, step, step_count, |dy, dx| (past(dy, dx) + 64) >> 7),
                    2 => fixed_grid_satd(&source, step, step_count, |dy, dx| (future(dy, dx) + 64) >> 7),
                    _ => fixed_grid_satd(&source, step, step_count, |dy, dx| (past(dy, dx) + future(dy, dx) + 128) >> 8),
                });
            }
            let mut sad=0;
            let satd=metric==2 && (step_count==4 || step_count==8);
            let mut residual=[[0i32;8];8];
            for (j,dy) in (half..side).step_by(step).enumerate() {
                for (i,dx) in (half..side).step_by(step).enumerate() {
                    let past=||sample(dy,dx,a,refs_y[0])*self.b_weight;
                    let future=||sample(dy,dx,b,refs_y[1])*(16-self.b_weight);
                    let prediction=(match lists {
                        1=>(past()+64)>>7,
                        2=>(future()+64)>>7,
                        _=>(past()+future()+128)>>8,
                    }).clamp(0,255);
                    let difference=source[j][i]-prediction;
                    sad+=if metric==1 {(difference*difference) as u32} else {difference.unsigned_abs()};
                    if satd { residual[j][i]=difference; }
                }
                // SAD and SSE cannot fall as more rows are evaluated.
                if !satd && sad >= cutoff {return None;}
            }
            if satd {
                let mut score=0;
                for row in (0..step_count).step_by(4) {
                    for col in (0..step_count).step_by(4) {
                        let part=std::array::from_fn::<_,4,_>(|i|std::array::from_fn(|j|residual[row+i][col+j]));
                        score+=satd4_local(part);
                    }
                }
                Some(score)
            } else {
                Some(sad)
            }
        };
        let motion_score = |lists, pair, cutoff| sampled_score(refs, lists, pair, cutoff);
        let co=motion_score(3,[Vector::ZERO;2],u32::MAX)?;
        let (radius, count, mv_cost, allowance)=bsearch_options();
        if radius!=0 && side<=32 {
            let radius = parent.map_or(radius, |_| radius.min(b_child_search_radius()));
            let local_child = parent.is_some() && radius <= 8;
            let count = if local_child { 1 } else { count };
            let quiet = quiet_b_range();
            let radius = if metric == 2 && quiet > 0 && co <= (step_count * step_count) as u32 * quiet {
                radius.min(16)
            } else { radius };
            let old_bar=co+co*allowance/100+2;
            let merges = self.b_spatial_merge([x, y], side);
            let rate_predictors = (cfg!(r180_b_signal_cache) && b_mvd_search() & 1 != 0)
                .then(|| self.b_predictors([x, y], side));
            let solve = |refs: [&Reference; 2], base: &TemporalUnit, motion, split, ceiling| {
                let signal = cfg!(r180_b_signal_cache).then(|| {
                    b_signal_bits_with_merge(motion, merges.as_ref(), rate_predictors.as_ref(), self.b_merge_count)
                });
                self.solve_b_motion_with_signal(refs, [x, y], side, q, base, motion, split, ceiling, signal)
            };
            let merge_offer = merges.into_iter().flatten().take(self.b_merge_count)
                .filter(|&motion| motion != BMotion::COLOCATED).filter_map(|motion| {
                mark_b_search(audit,motion,1);
                let references = self.selected_b_references(refs, motion.indices);
                let score = sampled_score(references, motion.lists, motion.vectors, old_bar)?;
                (score <= old_bar).then_some((score, references, motion))
            }).min_by_key(|row| row.0);
            let defer_merge = cfg!(r301_defer_merge) && b_spatial_search() != 3
                && (!b_prune_finalists() || !bound_b_candidate_residuals());
            let mut pending_merge = merge_offer.filter(|_| defer_merge);
            let early_merge = merge_offer.filter(|_| !defer_merge);
            let mut merge_trial = early_merge.and_then(|(_, references, motion)| {
                mark_b_search(audit,motion,2);
                #[cfg(r331_motion_reuse)]
                BMergeTrace::note(0);
                solve(references, old, motion, false, old.cost)
            });
            if b_spatial_search() == 3 && merge_trial.as_ref().is_some_and(|unit| unit.low_error_and_rate(side, q)) {
                return merge_trial;
            }
            let seed = merges.filter(|_| b_spatial_search() >= 2).map(|m| m[0]);
            let predictors = (b_mvd_search() & 6 != 0).then(|| self.b_predictors([x, y], side));
            let temporal = if b_anchor_seed() {
                // Use velocity measured on a coded anchor for the current
                // search. The slice still writes its ordinary spatial MVD.
                let [past, future] = self.bi_distance.unwrap().map(|list| list[0]);
                let center = [x + side / 2, y + side / 2];
                [Some(refs[1]), self.extra_b[1], Some(refs[0]), self.extra_b[0]].into_iter().flatten()
                    .find_map(|reference| Some([
                        reference.colocated_motion(center, luma.stride, past)?,
                        reference.colocated_motion(center, luma.stride, future)?,
                    ]))
            } else { None };
            let compass=[[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
            let (seed_position, _) = self.seed_position([x + side / 2, y + side / 2]);
            let coarse_seed = self.b_coarse.as_ref().map(|field| field.at(seed_position));
            let distant_seed = self.b_coarse.as_ref().and_then(|field| field.distant_at(seed_position));
            #[cfg(r332_b_camera)]
            let camera_seed = self.b_camera.map(|model| model.map(|motion| motion.at([x + side / 2, y + side / 2])));
            let flow_seed = if self.flow_finalist.is_none() {
                self.motion_flow.map(|field| field.map_or(Vector::ZERO, |field| {
                    field.at([x + side / 2, y + side / 2])
                }))
            } else { [Vector::ZERO; 2] };
            let retained_seeds = self.b_temporal.filter(|p| p.approximate && side >= p.minimum_side)
                .map(|p| self.retained_b_seeds(refs, [x, y], side, p));
            let colocated_seed = if cfg!(r270_temporal_seeds) && self.colocated_motion.is_some()
                && TemporalMotionPolicy::get().is_some_and(|policy| policy.extra_seeds)
            {
                self.temporal_merge_candidate([x, y], side)
            } else {
                None
            };
            let search_curves = || {
                #[cold]
                #[inline(never)]
                fn fallback_motion_score(
                    score: &dyn Fn(u8, [Vector; 2], u32) -> Option<u32>,
                    lists: u8, pair: [Vector; 2], cutoff: u32,
                ) -> Option<u32> {
                    score(lists, pair, cutoff)
                }
                struct BProbeCtx<'a> {
                    audit: Option<&'a BSearchAudit>,
                    visited: Option<std::cell::RefMut<'a, BProbeVisited>>,
                    shared_scores: Option<std::cell::RefMut<'a, SamePictureScores>>,
                    end: usize,
                    mvd_predictors: Option<BMotionPredictors>,
                    seed: Option<BMotion>,
                    mv_cost: i64,
                    limited_satd: bool,
                    co: u32,
                    fallback: &'a dyn Fn(u8, [Vector; 2], u32) -> Option<u32>,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    source: &'a [[i32; 8]; 8],
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    neon_source: Option<&'a [[i16; 8]; 8]>,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    cached_refs_y: [&'a [u8]; 2],
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r401_shared_grid_list))]
                    same_refs_y: bool,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    stride: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    search_height: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_x: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_y: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    grid: Option<b_grid_neon::ProbeGrid>,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    side: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step_count: usize,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    b_weight: i32,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    boundary_margin: u8,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    metric: i64,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
                    rows_guard: Option<std::cell::RefMut<'a, b_grid_neon::CompoundRowCache>>,
                }
                impl<'a> BProbeCtx<'a> {
                    #[inline]
                    fn test<const LISTS: u8>(
                        &mut self, curve: &mut [Option<(u32, [Vector; 2])>; 3], pair: [Vector; 2],
                    ) {
                        let motion = BMotion { lists: LISTS, indices: [0; 2], vectors: pair };
                        mark_b_search(self.audit, motion, 1);
                        if let Some(visited) = self.visited.as_deref_mut() {
                            if !visited.visit(pair) {
                                return;
                            }
                        } else if curve[..self.end].iter().flatten().any(|entry| entry.1 == pair) {
                            return;
                        }
                        let bits = if let Some(predictors) = self.mvd_predictors {
                            b_mvd_cost(motion, &predictors)
                        } else {
                            b_vector_bits(motion, self.seed)
                        };
                        let rate = (bits * self.mv_cost / 8) as u32;
                        let tail = curve[self.end - 1];
                        let limit = tail.map_or(u32::MAX, |entry| entry.0);
                        if rate >= limit { return; }
                        let cutoff = limit - rate;
                        let sad = 'eval: {
                            if cfg!(r175_reuse_zero_b_score) && self.limited_satd
                                && LISTS == 3 && pair == [Vector::ZERO; 2]
                            {
                                // The central bidirectional score has already been fully measured.
                                break 'eval (self.co <= cutoff).then_some(self.co);
                            }
                            let active = match LISTS {
                                1 if pair[1] == Vector::ZERO => Some(pair[0]),
                                2 if pair[0] == Vector::ZERO => Some(pair[1]),
                                3 if pair[0] == pair[1] => Some(pair[0]),
                                _ => None,
                            };
                            let cache_slot = if self.shared_scores.is_some() {
                                active.map(|vector| {
                                    let x = u32::from(vector.x as u16);
                                    let y = u32::from(vector.y as u16);
                                    let slot = ((x.wrapping_mul(0x9e37_79b9)
                                        ^ y.wrapping_mul(0xec13_ef19)) >> 25) as usize;
                                    (vector, slot)
                                })
                            } else {
                                None
                            };
                            if let (Some(scores), Some((vector, slot))) = (self.shared_scores.as_deref(), cache_slot) {
                                if let Some(cost) = scores.lookup(slot, vector) {
                                    match cost {
                                        SharedSampleCost::Exact(score) => break 'eval (score < cutoff).then_some(score),
                                        SharedSampleCost::RejectedAt(rejected) if cutoff <= rejected => break 'eval None,
                                        SharedSampleCost::RejectedAt(_) => {}
                                    }
                                }
                            }
                            // Single scoring site: avoids duplicating inlined NEON dispatch
                            // across cached and uncached paths.
                            let score = {
                                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                                if let Some(grid) = &self.grid {
                                    // When the shortlist is full, a candidate only enters if
                                    // `sad + rate < limit`, i.e., `sad <= cutoff - 1`.
                                    let satd_cutoff = if tail.is_some() { cutoff - 1 } else { cutoff };
                                    let src = self.neon_source.unwrap();
                                    let boundary = || boundary_grid_score(
                                        self.source, self.cached_refs_y, [self.stride, self.search_height],
                                        [self.motion_x, self.motion_y], self.side, self.step, LISTS, pair,
                                        self.b_weight, self.boundary_margin, self.metric, satd_cutoff,
                                    );
                                    #[cfg(r401_shared_grid_list)]
                                    let alias = LISTS == 3 && pair[0] == pair[1] && self.same_refs_y;
                                    #[cfg(not(r401_shared_grid_list))]
                                    let alias = false;
                                    if LISTS != 3 || alias {
                                        // Unidirectional seeds always have an inactive zero vector.
                                        let list = usize::from(LISTS == 2);
                                        debug_assert!(alias || pair[1 - list] == Vector::ZERO);
                                        let weight = if alias { 8 } else if list == 0 { self.b_weight } else { 16 - self.b_weight };
                                        if let Some(p) = grid.prediction(self.cached_refs_y[list], pair[list], weight) {
                                            b_grid_neon::score_uni(src, p, self.step, self.step_count, satd_cutoff)
                                        } else {
                                            boundary()
                                        }
                                    } else if let (Some(a), Some(b)) = (
                                        grid.prediction(self.cached_refs_y[0], pair[0], self.b_weight),
                                        grid.prediction(self.cached_refs_y[1], pair[1], 16 - self.b_weight),
                                    ) {
                                        #[cfg(r315_compound_rows)]
                                        let cache_arg = self.rows_guard.as_deref_mut().map(|rows| {
                                            let keys = pair.map(|v| u32::from(v.x as u16) | u32::from(v.y as u16) << 16);
                                            (rows, keys)
                                        });
                                        #[cfg(not(r315_compound_rows))]
                                        let cache_arg = None;
                                        b_grid_neon::score_bi(src, [a, b], self.step, self.step_count, satd_cutoff, cache_arg)
                                    } else {
                                        boundary()
                                    }
                                } else {
                                    fallback_motion_score(self.fallback, LISTS, pair, cutoff)
                                }
                                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                                {
                                    fallback_motion_score(self.fallback, LISTS, pair, cutoff)
                                }
                            };
                            if let (Some(scores), Some((vector, slot))) = (self.shared_scores.as_deref_mut(), cache_slot) {
                                let remembered = score.map_or(
                                    SharedSampleCost::RejectedAt(cutoff),
                                    SharedSampleCost::Exact,
                                );
                                scores.insert(slot, vector, remembered);
                                score.filter(|&s| s < cutoff)
                            } else {
                                score
                            }
                        };
                        let Some(sad) = sad else { return; };
                        let score = sad.saturating_add(rate);
                        if let Some(at) = curve[..self.end].iter().position(|old| old.is_none_or(|o| score < o.0)) {
                            for i in (at + 1..self.end).rev() { curve[i] = curve[i - 1]; }
                            curve[at] = Some((score, pair));
                        }
                    }
                }
                let mut curves: [[Option<(u32, [Vector; 2])>; 3]; 3] = [[None; 3]; 3];
                let mut ctx = BProbeCtx {
                    audit,
                    visited: deduplicate_b_probes().then(|| {
                        let mut guard = self.b_search_scratch.visited.borrow_mut();
                        guard.clear();
                        guard
                    }),
                    shared_scores: (cfg!(r181_alias_score) && self.b_weight == 8
                        && std::ptr::eq(refs[0], refs[1])).then(|| {
                        let mut guard = self.b_search_scratch.same_scores.borrow_mut();
                        guard.reset_with_center(co);
                        guard
                    }),
                    end: count.min(3),
                    mvd_predictors: predictors.filter(|_| b_mvd_search() & 4 != 0),
                    seed,
                    mv_cost,
                    limited_satd,
                    co,
                    fallback: &motion_score,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    source: &source,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    neon_source: neon_source.as_ref(),
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    cached_refs_y,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r401_shared_grid_list))]
                    same_refs_y: std::ptr::eq(cached_refs_y[0], cached_refs_y[1]),
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    stride: luma.stride,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    search_height,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_x,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    motion_y,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    side,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    step_count,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    grid: if neon_satd && cache.is_none() && neon_source.is_some()
                        && center.is_some() && (0..=16).contains(&self.b_weight)
                    {
                        b_grid_neon::ProbeGrid::new([motion_x, motion_y], [luma.stride, search_height], side)
                    } else { None },
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    b_weight: self.b_weight,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    boundary_margin: self.boundary_motion.margin,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    metric,
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", r315_compound_rows))]
                    rows_guard: compound_rows.map(|rows| rows.borrow_mut()),
                };
                let distances = if radius > 16 { &[1, 2, 4, 8, 16, 32, 64][..] }
                                else { &[1, 2, 4, radius][..] };
                let refinement = if radius > 16 { &[16, 8, 4, 2, 1][..] } else { &[2, 1][..] };
                let predictor_seeds = predictors.filter(|_| b_mvd_search() & 2 != 0);
                let gpu_mv = self.frame_motion.is_none()
                    .then(|| self.gpu_motion.and_then(|field| field.at(x, y, side)))
                    .flatten();
                let gpu_replace = gpu_mv.is_some()
                    && crate::heic::metal::metal_me_mode() == crate::heic::metal::MetalMeMode::ReplaceSearch;
                macro_rules! search_uni {
                    ($list:literal, $id:literal) => {
                        'uni: {
                            let uni = &mut curves[$list];
                            ctx.test::<$id>(uni, [Vector::ZERO; 2]);
                            // A full zero-cost shortlist cannot improve. Keep tracing
                            // all probes for replay and still search the other list.
                            if audit.is_none() && count == 1 && uni[0].is_some_and(|(score, _)| score == 0) {
                                break 'uni;
                            }
                            let make = |vector| {
                                let mut pair = [Vector::ZERO; 2];
                                pair[$list] = vector;
                                pair
                            };
                            if let Some(gm) = gpu_mv {
                                let v = gm.uni($list);
                                if v != Vector::ZERO {
                                    ctx.test::<$id>(uni, make(v));
                                }
                            }
                            if let Some(hint) = seed.filter(|motion| motion.uses($list) && motion.indices[$list] == 0) {
                                ctx.test::<$id>(uni, make(hint.vectors[$list]));
                            }
                            if let Some(hint) = parent.filter(|motion| motion.uses($list) && motion.indices[$list] == 0) {
                                let vector = hint.vectors[$list];
                                ctx.test::<$id>(uni, make(vector));
                                if !gpu_replace {
                                    for [dx, dy] in compass {
                                        ctx.test::<$id>(uni, make(Vector { x: vector.x + dx * 4, y: vector.y + dy * 4 }));
                                    }
                                }
                            }
                            if let Some(predictors) = predictor_seeds {
                                for vector in predictors[$list][0].into_iter().flatten() {
                                    ctx.test::<$id>(uni, make(vector));
                                }
                            }
                            if let Some(hint) = temporal { ctx.test::<$id>(uni, make(hint[$list])); }
                            if let Some(hint) = colocated_seed.filter(|motion| motion.uses($list)) {
                                ctx.test::<$id>(uni, make(hint.vectors[$list]));
                            }
                            for hint in retained_seeds.iter().flatten().flatten() {
                                ctx.test::<$id>(uni, make(hint[$list]));
                            }
                            if flow_seed[$list] != Vector::ZERO {
                                ctx.test::<$id>(uni, make(flow_seed[$list]));
                            }
                            #[cfg(r332_b_camera)]
                            if let Some(vector) = camera_seed[$list].filter(|&v| v != Vector::ZERO) {
                                ctx.test::<$id>(uni, make(vector));
                                for [dx, dy] in [[-1, 0], [1, 0], [0, -1], [0, 1]] {
                                    ctx.test::<$id>(uni, make(Vector { x: vector.x + 4 * dx, y: vector.y + 4 * dy }));
                                }
                            }
                            if let Some(vector) = coarse_seed.map(|pair| pair[$list]).filter(|&v| v != Vector::ZERO) {
                                ctx.test::<$id>(uni, make(vector));
                                if hex_me_policy().is_none() {
                                    for [dx, dy] in compass {
                                        ctx.test::<$id>(uni, make(Vector { x: vector.x + dx * 4, y: vector.y + dy * 4 }));
                                    }
                                }
                            }
                            if let Some(vector) = distant_seed.map(|pair| pair[$list]).filter(|&v| v != Vector::ZERO) {
                                ctx.test::<$id>(uni, make(vector));
                                if hex_me_policy().is_none() {
                                    for [dx, dy] in compass {
                                        ctx.test::<$id>(uni, make(Vector { x: vector.x + 8 * dx, y: vector.y + 8 * dy }));
                                    }
                                }
                            }
                            if gpu_replace {
                                // Metal GPU already evaluated +-radius coarse + full-res integer + half/qpel.
                                // Only run 1px polish if a spatial/temporal seed beat the GPU MV; always run 1/2px + 1/4px.
                                const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                                let need_int = gpu_mv.is_none_or(|gm| {
                                    uni[0].is_some_and(|(_, center)| center[$list] != gm.uni($list))
                                });
                                if need_int {
                                    if let Some((_, center)) = uni[0] {
                                        for [dx, dy] in DIA {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * 4, y: center[$list].y + dy * 4 }));
                                        }
                                    }
                                }
                                for d in [2i16, 1] {
                                    if let Some((_, center)) = uni[0] {
                                        for [dx, dy] in DIA {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * d, y: center[$list].y + dy * d }));
                                        }
                                    }
                                }
                            } else if let Some(hex) = hex_me_policy() {
                                // Wave 2 (hexagonal/diamond + hierarchical ME early-stop): 6-point iterative
                                // hexagon around best predictor, wide fallback only on large SAD,
                                // then 4-point small diamond at 1px / 1/2px / 1/4px.
                                const HEX: [[i16; 2]; 6] = [[8, 0], [-8, 0], [4, 8], [-4, 8], [4, -8], [-4, -8]];
                                const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                                for _ in 0..4 {
                                    let Some((before, center)) = uni[0] else { break; };
                                    for [dx, dy] in HEX {
                                        ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx, y: center[$list].y + dy }));
                                    }
                                    if uni[0].is_none_or(|(after, _)| after >= before) {
                                        break;
                                    }
                                }
                                let early_limit = hex.early_thresh * (step_count * step_count) as u32;
                                if radius > 16 && uni[0].is_none_or(|(cost, _)| cost > early_limit) {
                                    for [dx, dy] in compass {
                                        for d in [16i16, 32, 64].into_iter().filter(|&d| d <= radius) {
                                            ctx.test::<$id>(uni, make(Vector { x: dx * d, y: dy * d }));
                                        }
                                    }
                                    for _ in 0..4 {
                                        let Some((before, center)) = uni[0] else { break; };
                                        for [dx, dy] in HEX {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx, y: center[$list].y + dy }));
                                        }
                                        if uni[0].is_none_or(|(after, _)| after >= before) {
                                            break;
                                        }
                                    }
                                }
                                for _ in 0..2 {
                                    let Some((before, center)) = uni[0] else { break; };
                                    for [dx, dy] in DIA {
                                        ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * 4, y: center[$list].y + dy * 4 }));
                                    }
                                    if uni[0].is_none_or(|(after, _)| after >= before) {
                                        break;
                                    }
                                }
                                for d in [2i16, 1] {
                                    if let Some((_, center)) = uni[0] {
                                        for [dx, dy] in DIA {
                                            ctx.test::<$id>(uni, make(Vector { x: center[$list].x + dx * d, y: center[$list].y + dy * d }));
                                        }
                                    }
                                }
                            } else {
                                for [dx, dy] in compass {
                                    for d in distances.iter().copied().filter(|d| radius <= 16 || *d <= radius) {
                                        ctx.test::<$id>(uni, make(Vector { x: dx * d, y: dy * d }));
                                    }
                                }
                                for &d in refinement {
                                    if let Some((_, best)) = uni[0] {
                                        for [dx, dy] in compass {
                                            ctx.test::<$id>(uni, make(Vector { x: best[$list].x + dx * d, y: best[$list].y + dy * d }));
                                        }
                                    }
                                }
                            }
                        }
                    };
                }
                search_uni!(0, 1);
                if let Some(visited) = ctx.visited.as_deref_mut() { visited.clear(); }
                search_uni!(1, 2);
                if let Some(visited) = ctx.visited.as_deref_mut() { visited.clear(); }
                // A joint refinement remains near the best displaced references,
                // even if their independent errors substantially disagree.
                if let Some(gm) = gpu_mv {
                    ctx.test::<3>(&mut curves[2], gm.comp());
                }
                if flow_seed != [Vector::ZERO; 2] {
                    ctx.test::<3>(&mut curves[2], flow_seed);
                }
                #[cfg(r332_b_camera)]
                if let [Some(left), Some(right)] = camera_seed {
                    ctx.test::<3>(&mut curves[2], [left, right]);
                }
                for (i, left) in curves[0].into_iter().take(count).flatten().enumerate() {
                    for (j, right) in curves[1].into_iter().take(count).flatten().enumerate() {
                        ctx.test::<3>(&mut curves[2], [left.1[0], right.1[1]]);
                        if j == 0 { ctx.test::<3>(&mut curves[2], [left.1[0], Vector::ZERO]); }
                        if i == 0 { ctx.test::<3>(&mut curves[2], [Vector::ZERO, right.1[1]]); }
                    }
                }
                let [past, future] = self.bi_distance.unwrap().map(|list| list[0]);
                // The extra compass probes target blocks with no cheap
                // compound match. Keep the later seed and local refinements.
                let hex_policy = hex_me_policy();
                let sweep_cap = compound_sweep_limit();
                let effective_cap = if sweep_cap != 0 {
                    sweep_cap
                } else {
                    hex_policy.map_or(0, |h| h.compound_thresh)
                };
                let skip_sweep = effective_cap == u32::MAX
                    || (effective_cap != 0
                        && curves[2][0].is_some_and(|(cost, _)| {
                            cost <= effective_cap * (step_count * step_count) as u32
                        }));
                if !local_child && !skip_sweep {
                    if gpu_replace {
                        const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                        if let Some((_, center)) = curves[2][0] {
                            for [dx, dy] in DIA {
                                let v = Vector { x: dx, y: dy };
                                ctx.test::<3>(&mut curves[2], [
                                    Vector { x: center[0].x + v.x, y: center[0].y + v.y },
                                    center[1],
                                ]);
                                ctx.test::<3>(&mut curves[2], [
                                    center[0],
                                    Vector { x: center[1].x + v.x, y: center[1].y + v.y },
                                ]);
                            }
                        }
                    } else if hex_policy.is_some_and(|h| h.mode >= 2) {
                        // Compact 4-direction compound refinement around best uni-combined pair.
                        const DIA: [[i16; 2]; 4] = [[1, 0], [-1, 0], [0, 1], [0, -1]];
                        for d in [4i16, 1] {
                            let Some((_, center)) = curves[2][0] else { break; };
                            for [dx, dy] in DIA {
                                let v = Vector { x: dx * d, y: dy * d };
                                ctx.test::<3>(&mut curves[2], [
                                    Vector { x: center[0].x + v.x, y: center[0].y + v.y },
                                    center[1],
                                ]);
                                ctx.test::<3>(&mut curves[2], [
                                    center[0],
                                    Vector { x: center[1].x + v.x, y: center[1].y + v.y },
                                ]);
                                ctx.test::<3>(&mut curves[2], [
                                    Vector { x: center[0].x + v.x, y: center[0].y + v.y },
                                    Vector { x: center[1].x - v.x, y: center[1].y - v.y },
                                ]);
                            }
                        }
                    } else {
                        for [dx, dy] in compass {
                            for d in [1, 2, 4, radius] {
                                let v = Vector { x: dx * d, y: dy * d };
                                let a = Vector { x: v.x * past as i16 / 2, y: v.y * past as i16 / 2 };
                                let b = Vector { x: v.x * future as i16 / 2, y: v.y * future as i16 / 2 };
                                for pair in [[a, b], [v, Vector { x: -v.x, y: -v.y }], [v, Vector::ZERO], [Vector::ZERO, v]] {
                                    ctx.test::<3>(&mut curves[2], pair);
                                }
                            }
                        }
                    }
                }
                if let Some(hint) = seed.filter(|motion| motion.lists == 3 && motion.indices == [0; 2]) {
                    ctx.test::<3>(&mut curves[2], hint.vectors);
                }
                if let Some(hint) = parent.filter(|motion| motion.lists == 3 && motion.indices == [0; 2]) {
                    ctx.test::<3>(&mut curves[2], hint.vectors);
                }
                if let Some(hint) = temporal { ctx.test::<3>(&mut curves[2], hint); }
                if let Some(hint) = colocated_seed.filter(|motion| motion.lists == 3) {
                    ctx.test::<3>(&mut curves[2], hint.vectors);
                }
                for &hint in retained_seeds.iter().flatten().flatten() {
                    ctx.test::<3>(&mut curves[2], hint);
                }
                if let Some(pair) = coarse_seed.filter(|&pair| pair != [Vector::ZERO; 2]) {
                    ctx.test::<3>(&mut curves[2], pair);
                }
                if let Some([past, future]) = distant_seed.filter(|pair| !pair.contains(&Vector::ZERO)) {
                    ctx.test::<3>(&mut curves[2], [past, future]);
                }
                for &step in b_joint_steps() {
                    for list in 0..2 {
                        let Some((_, center)) = curves[2][0] else { continue; };
                        for [dx, dy] in compass {
                            let mut pair = center;
                            pair[list].x += dx * step;
                            pair[list].y += dy * step;
                            ctx.test::<3>(&mut curves[2], pair);
                        }
                    }
                }
                curves
            };
            let curves = if let Some(cache) = self.b_retry.filter(|_| parent.is_none() && b_mvd_search() & 6 == 0) {
                cache.shortlist(x, y, side, luma.stride, seed, search_curves)
            } else {
                search_curves()
            };
            let finish = |winner: Option<TemporalUnit>| {
                use crate::heic::video::SharedPastSearch;
                if matches!(self.bi_distance, Some([[a, b], [c, d]]) if a > 0 && b > 0 && a == d && b == c) {
                    match crate::heic::video::shared_past_search().map(|(_, search)| search) {
                        Some(SharedPastSearch::Lists) => return winner,
                        Some(SharedPastSearch::Reuse) => {
                            let unidirectional = std::array::from_fn(|list| {
                                [0, 1].map(|rank| curves[list][rank].map(|(_, v)| v[list]))
                            });
                            return self.reuse_anchor_vectors(refs, [x, y], side, q, winner.as_ref().unwrap_or(old),
                                unidirectional, audit).or(winner);
                        }
                        _ => {}
                    }
                }
                self.consider_secondary_b(refs, [x, y], side, q, old, winner, &sampled_score, audit)
            };
            let split_finalists = b_split_finalists(side);
            let fast_bound = b_prune_finalists();
            let mut bound = old.cost;
            let mut winner = None;
            let [exact_rounds, exact_min, _, exact_stage] = b_exact_refinement();
            let gradient = self.b_gradient.filter(|p| p.replace && side >= p.minimum_side);
            let refine = exact_rounds > 0 && side >= exact_min && exact_stage & 2 != 0
                && gradient.is_none()
                && !self.anchor_motion_policy(side).is_some_and(|policy| policy.replaces_sparse_refinement);
            let deduplicate = deduplicate_b_finalists();
            let mut attempted = [None; 12];
            let mut attempts = 0;
            let mut first_solve = |motion| {
                if !deduplicate {return true;}
                if attempted[..attempts].iter().any(|&old| old==Some(motion)) {
                    return false;
                }
                attempted[attempts] = Some(motion);
                attempts += 1;
                true
            };
            let mut shortlist_buf = [(0u8, 0usize, (0u32, [Vector::ZERO; 2])); 12];
            let mut shortlist_len = 0usize;
            for (idx, c) in curves.into_iter().enumerate() {
                for (rank, entry) in c.into_iter().flatten().enumerate() {
                    let lists = idx as u8 + 1;
                    let (score, pair) = entry;
                    if (lists != 3 || pair != [Vector::ZERO; 2]) && score <= old_bar && shortlist_len < shortlist_buf.len() {
                        shortlist_buf[shortlist_len] = (lists, rank, entry);
                        shortlist_len += 1;
                    }
                }
            }
            // Evaluate lowest-proxy-score finalists first so fast_bound tightens
            // ceiling immediately and prunes losing lists before CPU DCT+RDOQ.
            if fast_bound && shortlist_len > 1 && self.gpu_motion.is_some() {
                shortlist_buf[..shortlist_len].sort_unstable_by_key(|&(lists, rank, (score, _))| (score, rank, lists));
            }
            let shortlist = shortlist_buf[..shortlist_len].iter().copied();
            #[cfg(r387_exact_leaders)]
            let proxy_limit = exact_refinement_proxy_slack(side).filter(|_| refine).map(|slack| {
                let best = curves.iter().filter_map(|curve| curve[0].map(|entry| entry.0))
                    .min().unwrap_or(old_bar);
                u64::from(best) * (100 + slack) / 100 + 1
            });
            let mut solve_shortlist = |motion, split: bool, ceiling| {
                mark_b_search(audit, motion, 2);
                if !split && pending_merge.is_some_and(|(_, _, offered)| offered == motion) {
                    // The merge uses the same references and signal cost.
                    // A later merge attempt would face an equal or tighter ceiling.
                    pending_merge = None;
                }
                #[cfg(r331_motion_reuse)]
                if reuse_b_merge_solve() && !split
                    && early_merge.is_some_and(|(_, _, candidate)| candidate == motion)
                    && (ceiling == old.cost || (!cfg!(r301_plane_ceiling)
                        && (!b_prune_finalists() || !bound_b_candidate_residuals())))
                {
                    // The same prediction, references, quantizer, and syntax
                    // cost face the original or a tighter acceptance bound.
                    // Consume the trial where the duplicate normally wins.
                    // All subsequent rankings have an equal or lower ceiling.
                    BMergeTrace::note(1);
                    return merge_trial.take().filter(|unit| unit.cost < ceiling);
                }
                solve(refs, old, motion, split, ceiling)
            };
            let screening = if cfg!(r302_shortlist) && !bound_b_candidate_residuals() {
                finalist_screen()
            } else {
                FinalistScreen::Off
            };
            let gpu_prune = self.gpu_motion.is_some()
                && crate::heic::metal::metal_me_mode() == crate::heic::metal::MetalMeMode::ReplaceSearch;
            let best_proxy = if shortlist_len > 0 { shortlist_buf[0].2.0 } else { u32::MAX };
            let mut trusted_leads = [false; 3];
            let mut winning_offer = None;
            for (lists, rank, (score, vectors)) in shortlist {
                let motion = BMotion { lists, vectors, indices: [0; 2] };
                let ceiling = if fast_bound { bound } else { old.cost };
                let mut split = rank < split_finalists;
                if gpu_prune && winner.is_some() && best_proxy > 0 {
                    let score_u64 = u64::from(score);
                    let best_u64 = u64::from(best_proxy);
                    if split && score_u64 * 100 > best_u64 * 130 {
                        split = false;
                    }
                    let max_ratio = if rank > 0 { 120u64 } else { 145u64 };
                    if !split && score_u64 * 100 > best_u64 * max_ratio {
                        continue;
                    }
                }
                if split || first_solve(motion) {
                    let list = usize::from(lists - 1);
                    let skip_mask = if rank > 0 && !split && screening != FinalistScreen::Off {
                        shortlist_skip_mask(score, curves[list][0].unwrap().0, trusted_leads[list])
                    } else {
                        0
                    };
                    if !screening.rejects(skip_mask) {
                        let solved = solve_shortlist(motion, split, ceiling).filter(|unit| unit.cost < bound);
                        if screening == FinalistScreen::Audit {
                            count_shortlist_offer(rank, skip_mask, solved.is_some());
                        }
                        if let Some(unit) = solved {
                            if rank == 0 && screening != FinalistScreen::Off {
                                trusted_leads[list] = unit.low_error_and_rate(side, q);
                            }
                            winning_offer = Some((rank, skip_mask));
                            bound = unit.cost;
                            winner = Some(unit);
                        }
                    }
                }
                if rank == 0 && (refine || gradient.is_some_and(|p| p.inside_shortlist)) {
                    #[cfg(r387_exact_leaders)]
                    if proxy_limit.is_some_and(|limit| u64::from(score) > limit)
                        && !winner.as_ref().is_some_and(|unit| unit.b_motion() == motion)
                    {
                        continue;
                    }
                    let changed = if refine {
                        self.refine_exact_motion(refs, [x,y], side, q, motion)
                    } else {
                        self.gradient_b_candidate(refs, [x,y], side, q, motion, gradient.unwrap())
                    };
                    if let Some(unit) = changed
                        .filter(|&motion| first_solve(motion))
                        .and_then(|motion| solve_shortlist(motion, false, bound))
                    {
                        winning_offer = None;
                        bound = unit.cost;
                        winner = Some(unit);
                    }
                }
            }
            let merge_trial = pending_merge.and_then(|(_, references, motion)| {
                mark_b_search(audit, motion, 2);
                solve(references, old, motion, false, bound)
            }).or(merge_trial);
            if let Some(unit) = merge_trial.filter(|unit| unit.cost < bound) {
                winning_offer = None;
                winner = Some(unit);
            }
            if screening == FinalistScreen::Audit {
                count_shortlist_winner(winning_offer, winner.is_some());
            }
            let [rounds, grid, rate, min_side] = exact_b_single_settings();
            let base = winner.as_ref().unwrap_or(old);
            if rounds > 0 && side >= min_side && base.lists == 3 && base.coded() {
                let singles = std::array::from_fn(|list| {
                    [0, 1].map(|rank| curves[list][rank].map(|(_, vectors)| vectors[list]))
                });
                let motion = if grid == 8 {
                    self.exact_b_single_candidate::<8>(refs, [x, y], side, q, base.b_motion(), singles, rounds, rate as i64)
                } else {
                    self.exact_b_single_candidate::<4>(refs, [x, y], side, q, base.b_motion(), singles, rounds, rate as i64)
                };
                if let Some(candidate) = motion.and_then(|motion| {
                    mark_b_search(audit,motion,2);
                    let references = self.selected_b_references(refs, motion.indices);
                    solve(references, old, motion, false, base.cost)
                }) {
                    winner = Some(candidate);
                }
            }
            if local_child { return winner; }
            if !b_extra() {
                return finish(winner);
            }
            let ([seed_x, seed_y], seed_height) = self.seed_position([x + side / 2, y + side / 2]);
            let hints = self.b_seed.map(|seed| seed.at(seed_x, seed_y, luma.width, seed_height));
            let outside = |vector:Vector| vector.x.unsigned_abs().max(vector.y.unsigned_abs());
            let mut extra = [None::<(u32,[Vector;2])>;3];
            let rank = |best:&mut Option<(u32,[Vector;2])>, index:usize, pair:[Vector;2]| {
                mark_b_search(audit,BMotion {lists:index as u8+1,indices:[0;2],vectors:pair},1);
                if curves[index].iter().flatten().any(|entry| entry.1 == pair) {
                    return;
                }
                let bits=pair.into_iter().map(Vector::estimated_bits).sum::<i64>();
                let penalty=(bits*mv_cost/8) as u32;
                // Only solve a new candidate when it beats the original
                // approximation for its prediction direction.
                let limit=best.map_or(old_bar,|p|p.0).min(curves[index][0].map_or(old_bar,|p|p.0));
                if limit <= penalty {return;}
                let Some(error)=motion_score(index as u8+1,pair,limit-penalty) else {return;};
                if error < limit-penalty {
                    *best=Some((error+penalty,pair));
                }
            };
            for index in 0..2 {
                let seed=hints[index];
                if outside(seed)>radius as u16 {
                    let build=|vector| {
                        let mut pair=[Vector::ZERO;2];
                        pair[index]=vector;
                        pair
                    };
                    rank(&mut extra[index],index,build(seed));
                    for (x,y) in [(1,0),(-1,0),(0,1),(0,-1)] {
                        let v=Vector{x: seed.x+x, y:seed.y+y};
                        rank(&mut extra[index],index,build(v));
                    }
                }
                if let Some((_,pair))=curves[index][0].filter(|(_,p)|outside(p[index])>=radius.saturating_sub(1) as u16) {
                    let edge=pair[index];
                    for step in [3,6] {
                        let mut trial=pair;
                        trial[index]=Vector{
                            x:edge.x+edge.x.signum()*step* i16::from(edge.x.unsigned_abs()>=radius.saturating_sub(1) as u16),
                            y:edge.y+edge.y.signum()*step* i16::from(edge.y.unsigned_abs()>=radius.saturating_sub(1) as u16),
                        };
                        rank(&mut extra[index],index,trial);
                    }
                }
            }
            let known = std::array::from_fn::<_,2,_>(|i| {
                extra[i].or(curves[i][0]).map_or(Vector::ZERO, |p|p.1[i])
            });
            for pair in [known,[known[0],Vector::ZERO],[Vector::ZERO,known[1]],hints] {
                if pair.into_iter().any(|v|outside(v)>radius as u16) {
                    rank(&mut extra[2],2,pair);
                }
            }
            for (index,entry) in extra.into_iter().enumerate() {
                if let Some((_,pair))=entry {
                    let base=winner.as_ref().unwrap_or(old);
                    let motion = BMotion { lists: index as u8 + 1, vectors: pair, indices: [0; 2] };
                    mark_b_search(audit,motion,2);
                    if let Some(new) = solve(refs, base, motion, false, base.cost) {
                        winner=Some(new);
                    }
                }
            }
            return finish(winner);
        }
        let mut candidates=[None;3];
        let mut best=(co.saturating_sub(4)*97/100,[Vector::ZERO;2]);
        if bm_features()&1!=0 {
            let trial=|pair,best:&mut (u32,[Vector;2])| {
                if let Some(score)=motion_score(3,pair,best.0) {
                    if score<best.0 { *best=(score,pair); }
                }
            };
            for radius in [1,2,4] {
                for [dx,dy] in [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]] {
                    let a=Vector{x:radius*dx,y:radius*dy};
                    let b=Vector{x:-a.x,y:-a.y};
                    for pair in [[a,b],[a,Vector::ZERO],[Vector::ZERO,b]] {trial(pair,&mut best);}
                }
            }
        }
        if best.1!=[Vector::ZERO;2] {candidates[2]=Some((3,best.1));}
        if bm_features()&2!=0 {
            for l in [1,2] {
                let pair=[Vector::ZERO;2];
                if motion_score(l,pair,co.saturating_sub(2)).is_some_and(|error|error+2<co) {
                    candidates[l as usize-1]=Some((l,pair));
                }
            }
        }
        candidates.into_iter().flatten().filter_map(|(lists, vectors)| {
            let motion = BMotion { lists, vectors, indices: [0; 2] };
            mark_b_search(audit,motion,2);
            self.solve_b_motion(refs, [x,y], side, q, old, motion, false, old.cost)
        }).min_by_key(|unit|unit.cost)
    }

    pub(super) fn selected_b_references<'r>(&'r self, primary: [&'r Reference; 2], indices: [u8; 2]) -> [&'r Reference; 2] {
        std::array::from_fn(|list| if indices[list] == 0 { primary[list] } else { self.extra_b[list].unwrap() })
    }

    pub(super) fn solve_b_motion(&self, refs:[&Reference;2], [x,y]:[usize;2], side:usize,
                      q:Quantization, old:&TemporalUnit, motion: BMotion, try_split: bool, ceiling: i64) -> Option<TemporalUnit> {
        self.solve_b_motion_with_signal(refs, [x,y], side, q, old, motion, try_split, ceiling, None)
    }

    pub(super) fn solve_b_motion_with_signal(
        &self, refs: [&Reference; 2], [x, y]: [usize; 2], side: usize,
        q: Quantization, old: &TemporalUnit, motion: BMotion, try_split: bool, ceiling: i64,
        cached_bits: Option<i64>,
    ) -> Option<TemporalUnit> {
        self.solve_b_motion_with_errors(refs, [x, y], side, q, old.errors,
            motion, try_split, ceiling, cached_bits)
    }

    pub(super) fn solve_b_motion_with_errors(
        &self, refs: [&Reference; 2], [x, y]: [usize; 2], side: usize,
        q: Quantization, old_errors: [i64; 3], motion: BMotion, try_split: bool,
        ceiling: i64, cached_bits: Option<i64>,
    ) -> Option<TemporalUnit> {
        let BMotion { lists, vectors: pair, indices } = motion;
        let filters = [
            self.motion_filters(refs[0],[x,y],side,pair[0])?,
            self.motion_filters(refs[1],[x,y],side,pair[1])?,
        ];
        let motion_refs = refs.map(|reference| self.motion_reference(reference));
        let prune = !try_split && b_prune_finalists();
        macro_rules! solve_plane {
            ($n:literal, $wrap:expr, $component:expr, $cost_limit:expr, $error_limit:expr, $recon:expr) => {{
                let component = $component;
                let cost_limit = $cost_limit;
                let error_limit = $error_limit;
                let shift = usize::from(component != 0);
                let plane = &self.planes[component];
                let pos = [x >> shift, y >> shift];
                let weight = if component == 0 { self.b_weight } else { 8 };
                let (sample_lists, sample_weight) = b_sample_lists(refs, pair, lists, weight);
                let mut prediction_buf = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                predict_b_references_into::<$n>(
                    filters.map(|filter| filter[shift]), motion_refs, component, plane.stride,
                    sample_lists, sample_weight, &mut prediction_buf,
                );
                // SAFETY: predict_b_references_into initialized every element of prediction_buf.
                let prediction = unsafe { prediction_buf.assume_init_ref() };
                let unspent = (2 - component) as i64 * q.lambda;
                let limit = if prune && bound_b_candidate_residuals() { cost_limit + unspent } else { i64::MAX };
                let acceptance_limit = if cfg!(r301_plane_ceiling) && !try_split { cost_limit } else { i64::MAX };
                let recon_out: &mut std::mem::MaybeUninit<[[i32; $n]; $n]> = $recon;
                let result = self.solve_b_prediction_into(component, pos, prediction, q, $wrap, limit, acceptance_limit, recon_out);
                #[cfg(r301_plane_trace)]
                {
                    let traced = result.as_ref().map(|meta| SolvedBlock {
                        cost: meta.cost,
                        distortion: meta.distortion,
                        block: meta.block.clone(),
                        // SAFETY: solve_b_prediction_into initialized recon_out before returning Some.
                        reconstructed: unsafe { *recon_out.assume_init_ref() },
                    });
                    note_b_finalist_plane::<$n>(component, traced.as_ref(), cost_limit, error_limit);
                }
                let result = result?;
                (result.cost < cost_limit && result.distortion <= error_limit).then_some(result)
            }};
        }
        let rate = q.lambda * cached_bits.unwrap_or_else(|| self.b_signal_bits([x,y], side, motion));
        if rate >= ceiling { return None; }
        let [_, allowance] = bsearch_metric();
        let weighted = |[y, cb, cr]: [i64; 3]| 2 * y + cb + cr;
        let luma_limit = old_errors[0] * (100 + allowance) / 100;
        let color_limit = weighted(old_errors) * (100 + allowance) / 100;
        // Each residual plane costs at least one lambda and has
        // nonnegative squared error. A split can change every plane.
        let max_error = |limit| if try_split { i64::MAX } else { limit };
        let limit = |charged, left| {
            if try_split { i64::MAX } else { ceiling - charged - left * q.lambda }
        };
        let luma_cost_limit = limit(rate, 2);
        if luma_cost_limit <= q.lambda { return None; }
        let luma_error_limit = max_error(luma_limit.min(color_limit / 2));
        let (cost, errors, blocks, samples) = if cfg!(r302_defer_samples) {
            macro_rules! solve_planes {
                ($n:literal, $wrap_y:expr, $c:literal, $wrap_c:expr) => {{
                    let mut luma_recon = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                    let luma = solve_plane!($n, $wrap_y, 0, luma_cost_limit, luma_error_limit, &mut luma_recon)?;
                    let color_left = color_limit - 2 * luma.distortion;
                    let mut cb_recon = std::mem::MaybeUninit::<[[i32; $c]; $c]>::uninit();
                    let cb = solve_plane!($c, $wrap_c, 1, limit(rate + luma.cost, 1), max_error(color_left), &mut cb_recon)?;
                    let mut cr_recon = std::mem::MaybeUninit::<[[i32; $c]; $c]>::uninit();
                    let cr = solve_plane!($c, $wrap_c, 2, limit(rate + luma.cost + cb.cost, 0),
                        max_error(color_left - cb.distortion), &mut cr_recon)?;
                    // SAFETY: all three solve_plane! calls returned Some, initializing each recon buffer.
                    (
                        rate + luma.cost + cb.cost + cr.cost,
                        [luma.distortion, cb.distortion, cr.distortion],
                        [luma.block, cb.block, cr.block],
                        unsafe {
                            [
                                b_reconstruction_samples(luma_recon.assume_init_ref()),
                                b_reconstruction_samples(cb_recon.assume_init_ref()),
                                b_reconstruction_samples(cr_recon.assume_init_ref()),
                            ]
                        },
                    )
                }};
            }
            // Every plane can reject the motion candidate. Only a survivor
            // needs heap-owned pixels for the tree and any split comparison.
            match side {
                8 => solve_planes!(8, Coefficients::N8, 4, Coefficients::N4),
                16 => solve_planes!(16, Coefficients::N16, 8, Coefficients::N8),
                32 => solve_planes!(32, Coefficients::N32, 16, Coefficients::N16),
                _ => unreachable!(),
            }
        } else {
            let solve = |component: usize, cost_limit: i64, error_limit: i64| {
                macro_rules! materialize {
                    ($n:literal, $wrap:expr) => {{
                        let mut recon = std::mem::MaybeUninit::<[[i32; $n]; $n]>::uninit();
                        let block = solve_plane!($n, $wrap, component, cost_limit, error_limit, &mut recon)?;
                        // SAFETY: solve_plane! returned Some, initializing recon.
                        Some((block.cost, block.distortion, block.block,
                            b_reconstruction_samples(unsafe { recon.assume_init_ref() })))
                    }};
                }
                match side >> usize::from(component != 0) {
                    4 => materialize!(4, Coefficients::N4),
                    8 => materialize!(8, Coefficients::N8),
                    16 => materialize!(16, Coefficients::N16),
                    32 => materialize!(32, Coefficients::N32),
                    _ => unreachable!(),
                }
            };
            let (y_rate, y_error, y_block, y_pixels) = solve(0, luma_cost_limit, luma_error_limit)?;
            let color_left = color_limit - 2 * y_error;
            let (cb_rate, cb, cb_block, cb_pixels) = solve(1, limit(rate + y_rate, 1), max_error(color_left))?;
            let (cr_rate, cr, cr_block, cr_pixels) = solve(2, limit(rate + y_rate + cb_rate, 0), max_error(color_left - cb))?;
            (
                rate + y_rate + cb_rate + cr_rate,
                [y_error, cb, cr],
                [y_block, cb_block, cr_block],
                [y_pixels, cb_pixels, cr_pixels],
            )
        };
        let mut unit = TemporalUnit {
            b_rectangles: None,
            older: false, b_indices: indices, vector: pair[0], future: pair[1], lists,
            transform: None, cost, errors, partition: None, blocks, samples,
        };
        // A small transform may code the same motion cheaper. Compare its
        // reconstructed errors before rejecting the prediction itself.
        if try_split {
            self.split_b_transform(refs, [x,y], side, q, &mut unit);
        }
        let guard = self.boundary_motion.guard_planes;
        if guard != 0 && (0..2).any(|list| motion.uses(list)
            && filters[list].into_iter().any(Interpolation::uses_boundary))
            && (0..guard).any(|plane| unit.errors[plane] > old_errors[plane])
        {
            return None;
        }
        (unit.cost < ceiling && unit.errors[0] <= luma_limit && weighted(unit.errors) <= color_limit)
            .then_some(unit)
    }

    pub(super) fn solve_b_plane<const N: usize>(
        &self,
        component:usize,
        xy:[usize;2],
        references:[&Reference;2],
        vectors:[Vector;2],
        lists:u8,
        q:Quantization,
        wrap:fn(CoeffBuf<N>)->Coefficients,
    )->Option<SolvedBlock<N>> {
        let prediction = self.b_plane_prediction::<N>(component, xy, references, vectors, lists)?;
        self.solve_b_plane_prediction(component, xy, &prediction, q, wrap)
    }

    pub(super) fn b_plane_prediction<const N: usize>(
        &self, component: usize, xy: [usize; 2], references: [&Reference; 2],
        vectors: [Vector; 2], lists: u8,
    ) -> Option<[[i32; N]; N]> {
        let plane=&self.planes[component];
        let chroma=component!=0;
        let filter = |i| self.reference_filter(xy, N, vectors[i], chroma);
        let filters = [filter(0)?,filter(1)?];
        let weight = if chroma {8} else {self.b_weight};
        let (sample_lists, sample_weight) = b_sample_lists(references, vectors, lists, weight);
        Some(predict_b_references::<N>(
            filters, references.map(|reference| self.motion_reference(reference)),
            component, plane.stride, sample_lists, sample_weight,
        ))
    }

    pub(super) fn solve_b_plane_prediction<const N: usize>(
        &self, component: usize, [x, y]: [usize; 2], prediction: &[[i32; N]; N], q: Quantization,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) -> Option<SolvedBlock<N>> {
        self.solve_b_prediction(component, [x, y], prediction, q, wrap, i64::MAX, i64::MAX)
    }

    pub(super) fn solve_b_prediction<const N: usize>(
        &self, component: usize, [x, y]: [usize; 2], prediction: &[[i32; N]; N], q: Quantization,
        wrap: fn(CoeffBuf<N>) -> Coefficients, limit: i64, acceptance: i64,
    ) -> Option<SolvedBlock<N>> {
        let mut recon = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
        let meta = self.solve_b_prediction_into(component, [x, y], prediction, q, wrap, limit, acceptance, &mut recon)?;
        // SAFETY: solve_b_prediction_into initialized recon before returning Some.
        Some(meta.into_block(unsafe { recon.assume_init() }))
    }

    pub(super) fn solve_b_prediction_into<const N: usize>(
        &self, component: usize, [x, y]: [usize; 2], prediction: &[[i32; N]; N], q: Quantization,
        wrap: fn(CoeffBuf<N>) -> Coefficients, limit: i64, acceptance: i64,
        out_reconstructed: &mut std::mem::MaybeUninit<[[i32; N]; N]>,
    ) -> Option<SolvedMeta> {
        let chroma = component != 0;
        let solve = |out: &mut std::mem::MaybeUninit<[[i32; N]; N]>| {
            let mut source_buf = std::mem::MaybeUninit::<[[i32; N]; N]>::uninit();
            self.planes[component].source_block_into::<N>(x, y, &mut source_buf);
            // SAFETY: source_block_into initialized all elements of source_buf.
            let source = unsafe { source_buf.assume_init_ref() };
            solve_inter_coefficients_into(
                source, prediction, Scan::Diagonal, Kind::Dct, 8,
                AdaptiveOptions {
                    scaling: self.options.video_scaling.list(false, chroma),
                    residual_rate: self.options.residual_rate.map(|rate| rate.for_plane(chroma)),
                    ..self.options
                }, q.scale[component], q.lambda, wrap, limit, None, acceptance, out,
            )
        };
        if limit == i64::MAX && acceptance == i64::MAX {
            return self.inter_reconstructions.solve_into(component, [x, y], prediction, q,
                &self.options, true, wrap, out_reconstructed, solve);
        }
        solve(out_reconstructed)
    }

    pub(super) fn split_b_transform(
        &self,refs:[&Reference;2],[x,y]:[usize;2],side:usize,q:Quantization,unit:&mut TemporalUnit
    ) {
        let (sizes, min_cost, penalty, error)=bsplit_options();
        let selector=1<<(side.ilog2() as usize-3);
        if sizes & selector==0 || unit.partition.is_some() || unit.transform.is_some()
            || unit.cost < q.lambda*min_cost || split_settings().min<16 {
            return;
        }
        let half=side/2;
        let vectors=[unit.vector, unit.future];
        let coords=CHILDREN.map(|(dx,dy)|[x+dx*half,y+dy*half]);
        if side==8 {
            let before = unit.errors[0];
            let limit = before + before * error / 100;
            let mut distortion = 0;
            let mut parts = [None, None, None, None];
            for (xy, slot) in coords.into_iter().zip(&mut parts) {
                let Some(part) = self.solve_b_plane::<4>(0, xy, refs, vectors, unit.lists, q, Coefficients::N4) else { return; };
                distortion += part.distortion;
                if distortion > limit { return; }
                *slot = Some(part);
            }
            let current = self.solve_b_plane::<8>(0, [x, y], refs, vectors, unit.lists, q, Coefficients::N8).unwrap();
            // The common partition helper checks the passed-in error budget.
            unit.errors[0] = distortion;
            unit.consider_split_luma(parts.map(Option::unwrap), vectors, penalty * q.lambda, current.cost);
            if let Some(partition) = &mut unit.partition {
                partition.motion_partition = false;
            } else {
                unit.errors[0] = before;
            }
            return;
        }
        #[cfg(r328_split_planes)]
        if let Some(policy) = SplitPlanePolicy::get() {
            match side {
                16 => self.split_b_children::<8, 4, 16, 8>(refs, [x, y], q, unit, penalty, error, policy,
                    Coefficients::N8, Coefficients::N4),
                32 => self.split_b_children::<16, 8, 32, 16>(refs, [x, y], q, unit, penalty, error, policy,
                    Coefficients::N16, Coefficients::N8),
                _ => unreachable!(),
            }
            return;
        }
        let components=|xy:[usize;2],c:usize| {
            let sub=usize::from(c!=0);
            let pos=xy.map(|v|v>>sub);
            macro_rules! solve {
                ($n:literal,$wrap:expr)=>{{
                    let p=self.solve_b_plane::<$n>(c,pos,refs,vectors,unit.lists,q,$wrap)?;
                    Some((p.cost,p.distortion,p.block,
                        p.reconstructed.into_iter().flatten().map(|s|s as u8).collect::<Vec<_>>()))
                }}
            }
            match half>>sub {
                4=>solve!(4,Coefficients::N4),
                8=>solve!(8,Coefficients::N8),
                16=>solve!(16,Coefficients::N16),
                _=>None,
            }
        };
        let mut split=Vec::with_capacity(4);
        let mut sum=[0;3];
        let mut cost = q.lambda * (penalty + self.b_signal_bits([x, y], side, unit.b_motion()));
        let limits = unit.errors.map(|distortion| distortion + distortion * error / 100);
        for xy in coords {
            let mut parts = [None, None, None];
            for (component, slot) in parts.iter_mut().enumerate() {
                let Some(part) = components(xy, component) else { return; };
                cost += part.0;
                sum[component] += part.1;
                if cost >= unit.cost || sum[component] > limits[component] { return; }
                *slot = Some(part);
            }
            split.push(parts.map(Option::unwrap));
        }
        if !split.iter().flatten().any(|p| p.2.coded()) {
            return;
        }
        for component in 0..3 {
            let stride = side >> usize::from(component != 0);
            if unit.samples[component].len() < stride * stride {
                unit.samples[component].resize(stride * stride, 0);
            }
        }
        let mut split=split.into_iter();
        let children=Box::new(CHILDREN.map(|(dx,dy)|{
            let data=split.next().unwrap();
            let mut component=0;
            let blocks=data.map(|(_,_,block,pixels)| {
                let sub=usize::from(component!=0);
                let stride=side>>sub;
                let width=half>>sub;
                let origin=dy*width*stride+dx*width;
                for (y,row) in pixels.chunks_exact(width).enumerate() {
                    let at=origin+y*stride;
                    unit.samples[component][at..at+width].copy_from_slice(row);
                }
                component+=1;
                Some(block)
            });
            TransformTree::Leaf(blocks)
        }));
        unit.transform=Some(Box::new(TransformTree::Split {children,chroma:[None,None]}));
        unit.cost=cost;
        unit.errors=sum;
    }
}
