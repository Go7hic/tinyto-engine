use super::*;

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn clear(&mut self, x: usize, y: usize, side: usize) {
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, plane) in self.planes[..channels].iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            for row in y..y + side {
                let at = row * plane.stride + x;
                plane.reconstructed[at..at + side].fill(-1);
            }
        }
    }

    pub(super) fn unit(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        mpm: [u8; 3],
        q: Quantization,
    ) -> CodingUnit {
        let strong_smooth = self.options.still_strong_smooth || crate::heic::intra::strong_intra_smoothing();
        let refs = self.planes[0].references_with_smoothing(x, y, side, self.depth, strong_smooth);
        let base_modes = if self.refine_intra && !self.neutral_chroma && color_intra_options() & 16 != 0 { 4 } else { 2 };
        let keep = base_modes;
        let (modes, keep, mode_limit) = if refs.is_constant() {
            // All predictions have the same sampled error. Prefer the two
            // cheapest signaling modes, keeping the ascending tie order.
            let mut candidates = mpm;
            candidates.sort_unstable();
            ([candidates[0], candidates[1], candidates[2], candidates[2], candidates[2], candidates[2], candidates[2], candidates[2]], keep, 4)
        } else {
            let limit = self.p_intra_modes.map_or(keep, |p| p.0.max(keep))
                .max(self.key_transform.filter(|p| side >= p.minimum_side).map_or(0, |p| p.modes))
                .min(8);
            #[cfg(r364_intra_rank)]
            let ranking = if side == CTU && self.depth == 8 && self.use_inter_neighbours
                && limit == 2
            {
                intra32_ranking()
            } else {
                0
            };
            #[cfg(not(r364_intra_rank))]
            let ranking = 0;
            let limit = if ranking >= 2 { 4 } else { limit };
            let mut source = [[[0; 4]; 4]; 16];
            let tile_count = side / 8;
            let phase = |tile: usize| {
                if ranking == 1 {
                    [(tile / tile_count) & 1, (tile % tile_count) & 1]
                } else {
                    [0; 2]
                }
            };
            for tile in 0..tile_count * tile_count {
                let [dx, dy] = phase(tile);
                let x = x + (tile % tile_count) * 8 + dx;
                let y = y + (tile / tile_count) * 8 + dy;
                source[tile] = std::array::from_fn(|row| {
                    std::array::from_fn(|col| self.planes[0].original(x + 2 * col, y + 2 * row))
                });
            }
            let mut modes = [(i64::MAX, 0); 8];
            let preferred = if cfg!(r158_intra_priority) { mpm.as_slice() } else { &[] };
            let satd_cap = if self.options.still_full_satd { 8usize.max(limit) } else { limit };
            for mode in preferred.iter().copied().chain((0..35).filter(|mode| !preferred.contains(mode))) {
                let prediction = refs.prediction(mode, true, self.depth);
                let mut satd = if mpm.contains(&mode) { 0 } else { side as i64 };
                for (tile, samples) in source[..tile_count * tile_count].iter().enumerate() {
                    let [dx, dy] = phase(tile);
                    let predicted = prediction.subsampled(
                        tile % tile_count * 8 + dx, tile / tile_count * 8 + dy,
                    );
                    let residual = std::array::from_fn(|row| {
                        std::array::from_fn(|col| samples[row][col] - predicted[row][col])
                    });
                    satd += transform::hadamard_cost(residual);
                    if (satd, mode) >= modes[satd_cap - 1] {
                        break;
                    }
                }
                // The mode number resolves ties regardless of visit order.
                if let Some(at) = modes[..satd_cap].iter().position(|entry| (satd, mode) < *entry) {
                    modes.copy_within(at..satd_cap - 1, at + 1);
                    modes[at] = (satd, mode);
                }
            }
            if ranking == 2 || self.options.still_full_satd {
                // Re-score shortlisted modes on the odd sample phase for higher accuracy.
                let mut odd = [[[0; 4]; 4]; 16];
                for tile in 0..tile_count * tile_count {
                    let tx = x + (tile % tile_count) * 8 + 1;
                    let ty = y + (tile / tile_count) * 8 + 1;
                    odd[tile] = std::array::from_fn(|row| {
                        std::array::from_fn(|col| self.planes[0].original(tx + 2 * col, ty + 2 * row))
                    });
                }
                for (score, mode) in &mut modes[..satd_cap] {
                    if *score == i64::MAX {
                        continue;
                    }
                    let prediction = refs.prediction(*mode, true, self.depth);
                    *score += if mpm.contains(mode) { 0 } else { side as i64 };
                    for (tile, samples) in odd[..tile_count * tile_count].iter().enumerate() {
                        let predicted = prediction.subsampled(
                            tile % tile_count * 8 + 1, tile / tile_count * 8 + 1,
                        );
                        let residual = std::array::from_fn(|row| {
                            std::array::from_fn(|col| samples[row][col] - predicted[row][col])
                        });
                        *score += transform::hadamard_cost(residual);
                    }
                }
                modes[..satd_cap].sort_unstable();
            }
            let retained = if ranking == 3 { 4 } else if self.options.still_full_satd {
                limit
            } else {
                self.p_intra_modes.map_or(keep, |(_, slack)| {
                    let ceiling = modes[keep - 1].0 * (100 + slack) / 100;
                    keep + modes[keep..limit].iter().take_while(|row| row.0 <= ceiling).count()
                })
            };
            let mut mode_ids = modes.map(|(_, mode)| mode);
            let mut retained = retained;
            if self.options.still_full_satd {
                // Guarantee all 3 MPMs are in the RDO shortlist if slots remain.
                for &m in &mpm {
                    if !mode_ids[..retained].contains(&m) {
                        if retained < 8 {
                            mode_ids[retained] = m;
                            retained += 1;
                        } else if limit < 8 {
                            mode_ids[limit - 1] = m;
                        }
                    }
                }
            }
            (mode_ids, retained, retained.max(limit))
        };
        let mut best: Option<CodingUnit> = None;
        let mut reconstruction = self.take_saved();
        let mut last_won = false;
        let guard_additions = keep > base_modes && self.bi_distance.is_some_and(|refs| {
            if refs[1][0] < 0 {
                refs[0][0] > 0 && guard_retained_intra_modes()
            } else {
                refs[0][0] > 0 && refs[1][0] > 0
                    && compound_intra_modes().is_some_and(|policy| policy.guard)
            }
        });
        #[cfg(r365_intra_trials)]
        let mut trials = if self.depth == 8 && self.use_inter_neighbours
            && !self.neutral_chroma
        {
            IntraTrialPolicy::for_side(side).and_then(|policy| IntraTrials::new(self, [x, y], side, policy))
        } else {
            None
        };
        for (rank, &mode) in modes[..keep].iter().enumerate() {
            let mode_bits = if mpm.contains(&mode) { 2 } else { 6 };
            // Each of the three planes costs at least one even with no residual.
            if best
                .as_ref()
                .is_some_and(|unit| unit.cost <= q.lambda * (mode_bits + 3))
            {
                break;
            }
            // Whole-unit trials only write inside the unit, so its outside
            // samples are unchanged. Split trials use newly reconstructed edges.
            let full_trial = |picture: &mut Self| {
                let explicit = picture.choose_chroma_mode(x / 2, y / 2, side / 2, mode);
                Some(picture.intra_with_chroma_fit([x, y], side, mode, explicit, q, &refs))
            };
            #[cfg(r365_intra_trials)]
            let candidate = if let Some(trials) = &mut trials {
                let limit = best.as_ref().map_or(i64::MAX, |unit| unit.cost - q.lambda * mode_bits);
                trials.evaluate(self, mode, q, &refs, limit)
            } else {
                full_trial(self)
            };
            #[cfg(not(r365_intra_trials))]
            let candidate = full_trial(self);
            let Some((explicit_chroma, TransformCandidate {
                mut cost,
                errors,
                tree: transform,
            })) = candidate else {
                last_won = false;
                continue;
            };
            cost += q.lambda * 2 * i64::from(explicit_chroma.is_some());
            cost += q.lambda * mode_bits;
            last_won = best.as_ref().is_none_or(|best| cost < best.cost
                && (!guard_additions || rank < base_modes
                    || errors.into_iter().zip(best.errors).all(|(trial, old)| trial <= old)));
            if last_won {
                let unit = CodingUnit {
                    luma: LumaModes::Whole(IntraMode {
                        value: mode,
                        predicted: mpm,
                    }),
                    explicit_chroma,
                    transform,
                    cost,
                    errors,
                };
                // The second mode cannot beat this cost, and the block is
                // below the transform split threshold at every allowed size.
                if cost == q.lambda * 5 {
                    self.recycle_saved(reconstruction);
                    return unit;
                }
                best = Some(unit);
                self.save(x, y, side, &mut reconstruction);
            }
        }
        let mut best = best.unwrap();
        // Try a split transform while keeping the chosen prediction mode.
        let allow_transform_split = side == MIN_CU || !self.key_layout.is_some_and(|policy| policy.keep_large);
        if allow_transform_split && best.cost > q.lambda * (side * side) as i64 / 2 {
            let mode = best.luma.first();
            let modes = [mode, chroma_mode(mode, best.explicit_chroma)];
            let split_initial = if self.options.still_exact_rate {
                q.lambda * (4 + best.luma.entries()[0].bits() + 2 * i64::from(best.explicit_chroma.is_some()))
            } else {
                q.lambda * 4
            };
            if let Some(trial) =
                self.split_transform([x, y], side, modes, q, split_initial, best.cost, None)
            {
                best.transform = trial.tree;
                best.cost = trial.cost;
                best.errors = trial.errors;
            } else {
                self.restore(x, y, side, &reconstruction);
            }
        } else if !last_won {
            self.restore(x, y, side, &reconstruction);
        }
        if side >= 16 && best.cost > q.lambda * (side * side) as i64 / 2
            && let Some(refs) = self.bi_distance
            && refs[1][0] > 0
            && let Some((span, minimum_side, count)) = anchor_split_directions()
            && refs[0][0] >= span && side >= minimum_side
        {
            self.try_split_directions(
                [x, y], side, q, mpm, modes[..keep.min(count)].iter().copied(),
                &mut best, &mut reconstruction, true,
            );
        }
        if let Some(policy) = self.key_transform.filter(|p| side >= p.minimum_side) {
            self.choose_key_transform([x, y], side, q, mpm, &modes[..mode_limit], policy, &mut best, &mut reconstruction);
        }
        if self.options.still_chroma_rdo && !self.neutral_chroma {
            self.optimize_still_chroma_mode([x, y], side, q, &mut best, &mut reconstruction);
        }
        if self.refine_intra && side == MIN_CU {
            if self.refine_shared && best.cost > q.lambda * 22 {
                let candidates = [modes[0], modes[1]].into_iter().chain(mpm).chain([0, 1, 10, 26]);
                self.try_split_directions(
                    [x, y], side, q, mpm, candidates, &mut best, &mut reconstruction, false,
                );
            }
            if best.cost > q.lambda * 18 {
                self.save(x, y, side, &mut reconstruction);
                self.clear(x, y, side);
                if let Some(split) = self.intra_parts([x, y], q, best.luma.first(), best.cost) {
                    self.recycle_saved(reconstruction);
                    return split;
                }
                self.restore(x, y, side, &reconstruction);
            }
        }
        self.recycle_saved(reconstruction);
        best
    }

    pub(super) fn split_transform(
        &mut self,
        xy: [usize; 2],
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        cost: i64,
        limit: i64,
        maximum_errors: Option<[i64; 3]>,
    ) -> Option<TransformCandidate> {
        self.split_transform_to_depth(xy, side, modes, q, cost, limit, maximum_errors, 1)
    }

    pub(super) fn split_transform_to_depth(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        mut cost: i64,
        limit: i64,
        maximum_errors: Option<[i64; 3]>,
        depth_left: u8,
    ) -> Option<TransformCandidate> {
        self.clear(x, y, side);
        let half = side / 2;
        let split_chroma = half >= 8;
        let mut errors = [0; 3];
        let mut split_reconstruction = if depth_left > 1 && half > 4 {
            Some(self.take_saved())
        } else {
            None
        };
        let over = |errors: [i64; 3]| maximum_errors.is_some_and(|bounds|
            errors.into_iter().zip(bounds).any(|(error, bound)| error > bound));
        let children = CHILDREN.map(|(dx, dy)| {
            if cost >= limit || over(errors) {
                return None;
            }
            let [x, y] = [x + dx * half, y + dy * half];
            let planes = [true, split_chroma, split_chroma];
            let mut child = if cfg!(r255_intra_search) && depth_left == 1 {
                let Some(child) = self.transform_up_to(x, y, half, modes, q, planes, None, limit - cost) else {
                    cost = limit;
                    return None;
                };
                child
            } else {
                self.transform(x, y, half, modes, q, planes, None)
            };
            if depth_left > 1 && half > 4 && child.cost > q.lambda * (half * half) as i64 / 3 {
                let inner_limit = if cfg!(r255_intra_search) { child.cost.min(limit - cost) } else { child.cost };
                if !cfg!(r255_intra_search) || inner_limit > q.lambda * 2 {
                    let saved = split_reconstruction.as_mut().unwrap();
                    self.save(x, y, half, saved);
                    if let Some(split) = self.split_transform_to_depth(
                        [x, y], half, modes, q, q.lambda * 2, inner_limit, None, depth_left - 1,
                    ) {
                        child = split;
                    } else {
                        self.restore(x, y, half, saved);
                    }
                }
            }
            cost += child.cost;
            for (sum, error) in errors.iter_mut().zip(child.errors) {
                *sum += error;
            }
            Some(child.tree)
        });
        if let Some(buf) = split_reconstruction {
            self.recycle_saved(buf);
        }
        let chroma = [1, 2].map(|component| {
            if split_chroma || cost >= limit || over(errors) {
                return None;
            }
            let (score, error, block) =
                self.block(component, x / 2, y / 2, half, modes[1], q, None);
            cost += score;
            errors[component] += error;
            Some(block)
        });
        (cost < limit && !over(errors)).then(|| TransformCandidate {
            tree: TransformTree::Split {
                children: Box::new(children.map(Option::unwrap)),
                chroma,
            },
            cost,
            errors,
        })
    }

    pub(super) fn try_split_directions(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        predicted: [u8; 3],
        candidates: impl Iterator<Item = u8>,
        best: &mut CodingUnit,
        saved: &mut [Vec<i16>; 3],
        guard_chroma: bool,
    ) {
        // Each split transform can use edges reconstructed within this CU.
        let mut tried = 0u64;
        let mut keep = true;
        for value in candidates {
            let bit = 1 << value;
            if tried & bit != 0
                || (value == best.luma.first()
                    && matches!(best.transform, TransformTree::Split { .. }))
            {
                continue;
            }
            tried |= bit;
            if keep {
                self.save(x, y, side, saved);
            }
            let mode_bits = if predicted.contains(&value) { 2 } else { 6 };
            let limits = if guard_chroma {
                best.errors
            } else {
                [best.errors[0], i64::MAX, i64::MAX]
            };
            let trial = self.split_transform(
                [x, y],
                side,
                [value; 2],
                q,
                q.lambda * (4 + mode_bits),
                best.cost,
                Some(limits),
            );
            keep = trial.is_some();
            if let Some(trial) = trial {
                *best = CodingUnit {
                    luma: LumaModes::Whole(IntraMode { value, predicted }),
                    explicit_chroma: None,
                    transform: trial.tree,
                    cost: trial.cost,
                    errors: trial.errors,
                };
            }
        }
        if !keep {
            self.restore(x, y, side, saved);
        }
    }

    pub(super) fn intra_parts(
        &mut self,
        [x, y]: [usize; 2],
        q: Quantization,
        whole: u8,
        limit: i64,
    ) -> Option<CodingUnit> {
        // Intra NxN at the minimum CU size implies four luma TUs. A single
        // 4×4 block per chroma plane is still shared by the four luma blocks.
        let mut modes = [IntraMode {
            value: 1,
            predicted: [0; 3],
        }; 4];
        let mut error = 0;
        let mut cost = q.lambda * 3;
        let children = CHILDREN.map(|(dx, dy)| {
            if cost >= limit {
                return None;
            }
            let index = dy * 2 + dx;
            let px = x + 4 * dx;
            let py = y + 4 * dy;
            let left = if dx > 0 {
                modes[index - 1].value
            } else if px == 0 {
                1
            } else {
                self.intra_mode_at(px - 1, py)
            };
            let top = if dy > 0 {
                modes[index - 2].value
            } else if py % self.coding_side == 0 {
                1
            } else {
                self.intra_mode_at(px, py - 1)
            };
            let predicted = most_probable(left, top);
            let plane = &mut self.planes[0];
            let refs = plane.references(px, py, 4, self.depth);
            let source = plane.source_block::<4>(px, py);
            let (mode, block) =
                search_intra_part(&refs, source, whole, predicted, q, self.depth, self.options);
            modes[index] = mode;
            plane.set_block(px, py, &block.reconstructed);
            cost += block.cost;
            error += block.distortion;
            Some(TransformTree::Leaf([Some(block.block), None, None]))
        });
        let first = modes[0];
        let mut errors = [error, 0, 0];
        let (explicit_chroma, chroma) = if self.options.still_chroma_rdo && !self.neutral_chroma {
            let mut best_choice: Option<(i64, Option<u8>, [i64; 2], [Option<Block>; 2], [Vec<i16>; 2])> = None;
            let [cx, cy] = [x / 2, y / 2];
            let refs = [1, 2].map(|c| self.planes[c].references(cx, cy, 4, self.depth));
            for cand in [None, Some(0), Some(1), Some(2), Some(3)] {
                let cmode = chroma_mode(first.value, cand);
                let mut ccost = q.lambda * 2 * i64::from(cand.is_some());
                let mut cerr = [0i64; 2];
                let blocks = [1, 2].map(|component| {
                    let (b_cost, b_err, blk) = self.block(component, cx, cy, 4, cmode, q, Some(&refs[component - 1]));
                    ccost += b_cost;
                    cerr[component - 1] = b_err;
                    Some(blk)
                });
                if best_choice.as_ref().is_none_or(|b| ccost < b.0) {
                    let snap = [1, 2].map(|c| {
                        let plane = &self.planes[c];
                        let mut v = Vec::with_capacity(16);
                        for row in cy..cy + 4 {
                            let start = row * plane.stride + cx;
                            v.extend_from_slice(&plane.reconstructed[start..start + 4]);
                        }
                        v
                    });
                    best_choice = Some((ccost, cand, cerr, blocks, snap));
                }
            }
            let (ccost, cand, cerr, blocks, snap) = best_choice.unwrap();
            for (c, pix) in [1, 2].into_iter().zip(snap) {
                let plane = &mut self.planes[c];
                for (row, src) in pix.chunks_exact(4).enumerate() {
                    let start = (cy + row) * plane.stride + cx;
                    plane.reconstructed[start..start + 4].copy_from_slice(src);
                }
            }
            cost += ccost;
            errors[1] = cerr[0];
            errors[2] = cerr[1];
            (cand, blocks)
        } else {
            let explicit_chroma = self.choose_chroma_mode(x / 2, y / 2, 4, first.value);
            let cmode = chroma_mode(first.value, explicit_chroma);
            let chroma = [1, 2].map(|component| {
                if self.neutral_chroma {
                    cost += q.lambda;
                    return Some(Block { coefficients: None, scan: Scan::Diagonal, skip: false });
                }
                let (bits, err, ru) = self.block(component, x / 2, y / 2, 4, cmode, q, None);
                cost += bits;
                errors[component] = err;
                Some(ru)
            });
            cost += q.lambda * 2 * i64::from(explicit_chroma.is_some());
            (explicit_chroma, chroma)
        };
        if cost >= limit {
            return None;
        }
        let luma = if modes.iter().all(|mode| mode.value == first.value) {
            // 2Nx2N with a split transform reconstructs the same samples
            // when all four directions agree. It can signal the mode once.
            let bits = modes.into_iter().map(IntraMode::bits).sum::<i64>();
            cost -= q.lambda * (bits - first.bits() - 1);
            LumaModes::Whole(first)
        } else {
            LumaModes::Parts(modes)
        };
        Some(CodingUnit {
            luma,
            explicit_chroma,
            transform: TransformTree::Split {children:Box::new(children.map(Option::unwrap)),chroma},
            cost,
            errors,
        })
    }

    pub(super) fn optimize_still_chroma_mode(
        &mut self,
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        best: &mut CodingUnit,
        saved: &mut [Vec<i16>; 3],
    ) {
        let luma_mode = best.luma.first();
        let initial = best.explicit_chroma;
        let base_chroma_rate = |choice: Option<u8>| q.lambda * 2 * i64::from(choice.is_some());
        // Re-evaluate initial chroma to obtain exact chroma-only RD cost matching refit_intra_shape.
        self.save(x, y, side, saved);
        let base = self.refit_intra_shape(
            &best.transform, [x, y], side, [luma_mode, chroma_mode(luma_mode, initial)], q, false,
        );
        let base_total = base.cost + base_chroma_rate(initial);
        let mut winner_cost = base_total;
        let mut winner_choice = initial;
        let mut winner_tree: Option<TransformCandidate> = None;
        let mut best_chroma_pix = [Vec::new(), Vec::new()];
        let [cx, cy, cside] = [x / 2, y / 2, side / 2];
        for cand in [None, Some(0), Some(1), Some(2), Some(3)] {
            if cand == initial {
                continue;
            }
            self.clear_chroma_region([x, y], side);
            let trial = self.refit_intra_shape(
                &best.transform, [x, y], side, [luma_mode, chroma_mode(luma_mode, cand)], q, false,
            );
            let trial_total = trial.cost + base_chroma_rate(cand);
            if trial_total < winner_cost {
                winner_cost = trial_total;
                winner_choice = cand;
                winner_tree = Some(trial);
                for (i, plane) in self.planes[1..].iter().enumerate() {
                    best_chroma_pix[i].clear();
                    best_chroma_pix[i].reserve(cside * cside);
                    for row in cy..cy + cside {
                        let start = row * plane.stride + cx;
                        best_chroma_pix[i].extend_from_slice(&plane.reconstructed[start..start + cside]);
                    }
                }
            }
        }
        if let Some(trial) = winner_tree {
            for (i, plane) in self.planes[1..].iter_mut().enumerate() {
                for (row, src) in best_chroma_pix[i].chunks_exact(cside).enumerate() {
                    let start = (cy + row) * plane.stride + cx;
                    plane.reconstructed[start..start + cside].copy_from_slice(src);
                }
            }
            best.cost += winner_cost - base_total;
            best.explicit_chroma = winner_choice;
            best.transform = trial.tree;
            best.errors[1] = trial.errors[1];
            best.errors[2] = trial.errors[2];
        } else {
            self.restore(x, y, side, saved);
        }
    }

    pub(super) fn choose_chroma_mode(&self, x: usize, y: usize, side: usize, luma: u8) -> Option<u8> {
        if !self.options.search_chroma || self.neutral_chroma {
            return None;
        }
        let refs = [1, 2].map(|index| self.planes[index].references(x, y, side, self.depth));
        best_intra_chroma(luma, (side * side) as i64, |mode| {
            self.intra_chroma_sample_cost(x, y, side, mode, &refs)
        })
    }

    pub(super) fn intra_chroma_sample_cost(
        &self, x: usize, y: usize, side: usize, mode: u8, refs: &[References; 2],
    ) -> i64 {
        let mut cost = 0;
        for (plane, refs) in self.planes[1..].iter().zip(refs) {
            let prediction = refs.prediction(mode, false, self.depth);
            for row in (0..side).step_by(2) {
                for col in (0..side).step_by(2) {
                    let error = prediction.sample(col, row) - plane.original(x + col, y + row);
                    cost += i64::from(error).abs();
                }
            }
        }
        cost
    }

    #[inline]
    pub(super) fn take_saved(&mut self) -> [Vec<i16>; 3] {
        self.save_pool
            .pop()
            .unwrap_or_else(|| std::array::from_fn(|_| Vec::new()))
    }

    #[inline]
    pub(super) fn recycle_saved(&mut self, buf: [Vec<i16>; 3]) {
        self.save_pool.push(buf);
    }

    pub(super) fn save(&self, x: usize, y: usize, side: usize, saved: &mut [Vec<i16>; 3]) {
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, pixels) in saved[..channels].iter_mut().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            let plane = &self.planes[component];
            pixels.clear();
            pixels.reserve(side * side);
            for row in y..y + side {
                let start = row * plane.stride + x;
                pixels.extend_from_slice(&plane.reconstructed[start..start + side]);
            }
        }
    }

    pub(super) fn restore(&mut self, x: usize, y: usize, side: usize, saved: &[Vec<i16>; 3]) {
        let channels = if self.neutral_chroma { 1 } else { 3 };
        for (component, pixels) in saved[..channels].iter().enumerate() {
            let shift = usize::from(component != 0);
            let (x, y, side) = (x >> shift, y >> shift, side >> shift);
            let plane = &mut self.planes[component];
            for (row, src) in pixels.chunks_exact(side).enumerate() {
                let start = (y + row) * plane.stride + x;
                plane.reconstructed[start..start + side].copy_from_slice(src);
            }
        }
    }

    pub(super) fn transform(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        active: [bool; 3],
        luma_refs: Option<&References>,
    ) -> TransformCandidate {
        self.transform_up_to(x, y, side, modes, q, active, luma_refs, i64::MAX)
            .expect("unbounded transform cost")
    }

    pub(super) fn transform_up_to(
        &mut self,
        x: usize,
        y: usize,
        side: usize,
        modes: [u8; 2],
        q: Quantization,
        active: [bool; 3],
        luma_refs: Option<&References>,
        limit: i64,
    ) -> Option<TransformCandidate> {
        let mut cost = 0;
        let mut errors = [0; 3];
        let blocks = std::array::from_fn(|component| {
            if !active[component] || cost >= limit {
                return None;
            }
            let shift = usize::from(component != 0);
            let (score, error, block) = self.block(
                component,
                x >> shift,
                y >> shift,
                side >> shift,
                modes[shift],
                q,
                if shift == 0 { luma_refs } else { None },
            );
            debug_assert!(score >= 0);
            cost += score;
            errors[component] += error;
            Some(block)
        });
        (cost < limit).then_some(TransformCandidate {
            cost,
            errors,
            tree: TransformTree::Leaf(blocks),
        })
    }

    pub(super) fn block(
        &mut self,
        component: usize,
        x: usize,
        y: usize,
        side: usize,
        mode: u8,
        q: Quantization,
        refs: Option<&References>,
    ) -> (i64, i64, Block) {
        let luma = component == 0;
        let mut options = self.options;
        options.intra_residual = options.intra_residual
            .filter(|policy| side >= policy.minimum_side && policy.planes & (1 << component) != 0);
        #[cfg(r364_intra_size_policy)]
        if luma {
            options.intra_residual = intra_luma_size_policy(options.intra_residual, side);
        }
        let plane = &mut self.planes[component];
        if !luma && self.neutral_chroma {
            // Intra references and their midpoint fallback agree on 128.
            return (
                q.lambda,
                0,
                Block {
                    coefficients: None,
                    scan: Scan::Diagonal,
                    skip: false,
                },
            );
        }
        let fresh;
        let refs = match refs {
            Some(refs) => refs,
            None => {
                let smooth = luma && (self.options.still_strong_smooth || crate::heic::intra::strong_intra_smoothing());
                fresh = plane.references_with_smoothing(x, y, side, self.depth, smooth);
                &fresh
            }
        };
        match side {
            4 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N4,
            ),
            8 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N8,
            ),
            16 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N16,
            ),
            32 => solve_block(
                plane,
                refs,
                [x, y],
                mode,
                luma,
                self.depth,
                options,
                q.scale[component],
                q.lambda,
                Coefficients::N32,
            ),
            _ => unreachable!(),
        }
    }
}

pub(in crate::heic) fn cell_shift(x: usize, y: usize) -> usize {
    (y % CTU / MIN_CU) * CU_PER_CTU + x % CTU / MIN_CU
}

pub(super) fn ctu_index(x: usize, y: usize, width: usize) -> usize {
    y / CTU * width.div_ceil(CTU) + x / CTU
}

pub(super) fn region_mask(x: usize, y: usize, side: usize) -> u16 {
    // A bit marks one 8×8 luma block in the CTU's 4×4 grid. A 16×16
    // region covers two adjacent pairs of bits in consecutive rows.
    match side {
        CTU => u16::MAX,
        16 => 0x33 << cell_shift(x, y),
        MIN_CU => 1 << cell_shift(x, y),
        _ => unreachable!(),
    }
}
