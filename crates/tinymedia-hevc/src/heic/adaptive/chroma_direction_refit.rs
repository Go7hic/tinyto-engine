use super::*;

#[derive(Clone, Copy)]
pub(super) struct ChromaDirectionPolicy {
    pub(super) roles: u8,
    pub(super) candidates: usize,
    pub(super) rate_percent: i64,
    pub(super) block_loss_milli: i64,
    pub(super) picture_loss_milli: i64,
    pub(super) bias_milli: i64,
    pub(super) residual: Option<IntraResidualPolicy>,
    pub(super) movement_milli: Option<i64>,
}

pub(super) struct ChromaDirectionFit {
    pub(super) policy: ChromaDirectionPolicy,
    pub(super) used: [i64; 2],
    pub(super) poc: u8,
    pub(super) trace: bool,
    pub(super) shadow: bool,
}

impl ChromaDirectionFit {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        let policy = (crate::scoped_once!(Option<ChromaDirectionPolicy>, || {
            let raw = crate::preset::tuning_var("R245_CHROMA_DIRECTIONS").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 15;
            let candidates = fields.next()?.parse::<usize>().ok()?.min(4);
            let mut number = |limit| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(0, limit));
            Some(ChromaDirectionPolicy {
                roles, candidates, rate_percent: number(240)?.max(20),
                block_loss_milli: number(1600)?, picture_loss_milli: number(200)?,
                bias_milli: number(800)?,
                residual: crate::preset::tuning_var("R245_CHROMA_LEVELS").ok().and_then(|value| {
                    IntraResidualPolicy::read(&mut value.split(','))
                }),
                movement_milli: crate::preset::tuning_var("R245_CHROMA_MOVEMENT").ok()
                    .and_then(|value| value.parse::<i64>().ok())
                    .filter(|value| (0..=64_000).contains(value)),
            })
        })).filter(|p| role & p.roles != 0
            && (p.candidates != 0 || p.residual.is_some()) && chroma_rd_picture_allowed(poc))?;
        Some(Self {
            policy, used: [0; 2], poc,
            trace: crate::preset::tuning_var_os("R245_CHROMA_TRACE").is_some(),
            shadow: crate::preset::tuning_var_os("R245_CHROMA_SHADOW").is_some(),
        })
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_chroma_directions(
        &mut self, tree: &mut Tree, origin: [usize; 2], q: Quantization, contexts: &Contexts,
        range: u16, delta: Option<i32>, fit: &mut ChromaDirectionFit,
    ) {
        let [x, y] = origin;
        if !contains_intra(tree) || x + CTU > self.planes[0].width || y + CTU > self.planes[0].height {
            return;
        }
        let mut original = std::array::from_fn(|_| Vec::new());
        self.save(x, y, CTU, &mut original);
        let mut trial = tree.clone();
        self.clear_chroma_region(origin, CTU);
        let old_residual = self.options.intra_residual;
        self.options.intra_residual = fit.policy.residual.or(old_residual);
        let changes = self.rebuild_chroma_tree(&mut trial, origin, CTU, origin, &original, q, fit.policy);
        self.options.intra_residual = old_residual;
        if changes == 0 && fit.policy.residual.is_none() {
            self.restore(x, y, CTU, &original);
            return;
        }
        let loss = self.chroma_direction_loss(origin, &original, fit.policy);
        let progress = (y / 2 * self.planes[1].width + (x / 2 + CTU / 2) * (CTU / 2)) as i64;
        let area = (CTU * CTU / 4) as i64;
        let bounded = loss.is_some_and(|loss| {
            loss.into_iter().zip(fit.used).all(|(change, used)| {
                change * 1000 <= area * fit.policy.block_loss_milli
                    && (used + change) * 1000 <= progress * fit.policy.picture_loss_milli
            })
        });
        if !bounded && !fit.trace {
            self.restore(x, y, CTU, &original);
            return;
        }
        let count = |tree| contexts.count_inter_tree(range, self, origin, CTU, tree, delta);
        let saved = count(tree) - count(&mut trial);
        let accepted = bounded && saved > 0
            && loss.unwrap().into_iter().sum::<i64>() * 100 < saved * q.lambda * fit.policy.rate_percent;
        if fit.trace {
            eprintln!("R245_CHROMA\t{}\t{x}\t{y}\t{changes}\t{saved}\t{loss:?}\t{}",
                fit.poc, u8::from(accepted));
        }
        if accepted && !fit.shadow {
            *tree = trial;
            for (total, change) in fit.used.iter_mut().zip(loss.unwrap()) {
                *total += change;
            }
        } else {
            self.restore(x, y, CTU, &original);
        }
    }

    pub(super) fn clear_chroma_region(&mut self, [x, y]: [usize; 2], side: usize) {
        let [x, y, side] = [x, y, side].map(|value| value / 2);
        for plane in &mut self.planes[1..] {
            for row in y..y + side {
                let start = row * plane.stride + x;
                plane.reconstructed[start..start + side].fill(-1);
            }
        }
    }

    pub(super) fn rebuild_chroma_tree(
        &mut self, tree: &mut Tree, xy: [usize; 2], side: usize, origin: [usize; 2],
        original: &[Vec<i16>; 3], q: Quantization, policy: ChromaDirectionPolicy,
    ) -> usize {
        let [x, y] = xy;
        match tree {
            Tree::Split(children) => {
                let half = side / 2;
                CHILDREN.into_iter().zip(children.iter_mut()).map(|((dx, dy), child)| {
                    child.as_deref_mut().map_or(0, |child| {
                        self.rebuild_chroma_tree(child, [x + dx * half, y + dy * half],
                            half, origin, original, q, policy)
                    })
                }).sum()
            }
            Tree::Leaf(unit) => self.refit_chroma_mode(unit, xy, side, q, policy),
            Tree::Temporal(_) | Tree::Copy(_) => {
                let [cx, cy, size] = [x / 2, y / 2, side / 2];
                let [dx, dy] = [(x - origin[0]) / 2, (y - origin[1]) / 2];
                for (plane, samples) in self.planes[1..].iter_mut().zip(&original[1..]) {
                    for row in 0..size {
                        let at = (cy + row) * plane.stride + cx;
                        let from = (dy + row) * (CTU / 2) + dx;
                        plane.reconstructed[at..at + size].copy_from_slice(&samples[from..from + size]);
                    }
                }
                0
            }
        }
    }

    pub(super) fn refit_chroma_mode(
        &mut self, unit: &mut CodingUnit, [x, y]: [usize; 2], side: usize,
        q: Quantization, policy: ChromaDirectionPolicy,
    ) -> usize {
        let luma = unit.luma.first();
        let inherited = unit.explicit_chroma;
        let encode = |picture: &mut Self, mode| {
            picture.refit_intra_shape(&unit.transform, [x, y], side,
                [luma, chroma_mode(luma, mode)], q, false)
        };
        let mut best = encode(self, inherited);
        if policy.candidates == 0 {
            unit.transform = best.tree;
            unit.errors[1..].copy_from_slice(&best.errors[1..]);
            return 0;
        }
        let [cx, cy, size] = [x / 2, y / 2, side / 2];
        let refs = [1, 2].map(|component| self.planes[component].references(cx, cy, size, self.depth));
        let price = |mode: Option<u8>| i64::from(mode.is_some()) * 2 * q.lambda;
        let sample_cost = |mode| {
            let direction = chroma_mode(luma, mode);
            let mut cost = price(mode) / 2;
            for (plane, refs) in self.planes[1..].iter().zip(&refs) {
                let prediction = refs.prediction(direction, false, self.depth);
                for row in (0..size).step_by(2) {
                    for col in (0..size).step_by(2) {
                        cost += i64::from(prediction.sample(col, row) - plane.original(cx + col, cy + row)).abs();
                    }
                }
            }
            cost
        };
        let mut shortlist = [None, Some(0), Some(1), Some(2), Some(3)].map(|mode| (sample_cost(mode), mode));
        shortlist.sort_unstable();
        let baseline = best.errors;
        let mut winner = inherited;
        let mut pixels = std::array::from_fn(|_| Vec::new());
        let candidates = shortlist.into_iter().map(|(_, mode)| mode)
            .filter(|&mode| mode != inherited).take(policy.candidates);
        for mode in candidates {
            self.save(x, y, side, &mut pixels);
            self.clear_chroma_region([x, y], side);
            let trial = encode(self, mode);
            let cost = |candidate: &TransformCandidate, choice| {
                let distortion = candidate.errors[1] + candidate.errors[2];
                100 * distortion + policy.rate_percent * (candidate.cost + price(choice) - distortion)
            };
            let limit = (size * size) as i64 * policy.block_loss_milli / 1000;
            if (1..=2).all(|c| trial.errors[c] <= baseline[c] + limit)
                && cost(&trial, mode) < cost(&best, winner)
            {
                best = trial;
                winner = mode;
            } else {
                self.restore(x, y, side, &pixels);
            }
        }
        unit.explicit_chroma = winner;
        unit.transform = best.tree;
        unit.errors[1..].copy_from_slice(&best.errors[1..]);
        usize::from(winner != inherited)
    }

    pub(super) fn chroma_direction_loss(
        &self, [x, y]: [usize; 2], original: &[Vec<i16>; 3], policy: ChromaDirectionPolicy,
    ) -> Option<[i64; 2]> {
        let [x, y] = [x / 2, y / 2];
        let side = CTU / 2;
        let mut loss = [0; 2];
        for (c, plane) in self.planes[1..].iter().enumerate() {
            let (change, movement) = measure_chroma_patch(plane, [x, y], side, &original[c + 1], policy.bias_milli)?;
            loss[c] = change;
            if policy.movement_milli.is_some_and(|limit| movement * 1000 > (side * side) as i64 * limit) {
                return None;
            }
        }
        Some(loss)
    }
}

pub(super) fn measure_chroma_patch<T: Copy + Into<i32>>(
    plane: &Plane<'_, T>, [x, y]: [usize; 2], side: usize, original: &[i16], bias_milli: i64,
) -> Option<(i64, i64)> {
    let (mut error, mut movement) = (0, 0);
    for top in (0..side).step_by(4) {
        for left in (0..side).step_by(4) {
            let mut bias = [0i64; 2];
            for row in top..top + 4 {
                for col in left..left + 4 {
                    let before = original[row * side + col];
                    let after = plane.reconstructed[(y + row) * plane.stride + x + col];
                    if before < 0 || after < 0 {
                        if before == after { continue; }
                        return None;
                    }
                    let source = plane.original(x + col, y + row);
                    let old = i64::from(source - i32::from(before));
                    let new = i64::from(source - i32::from(after));
                    movement += (new - old) * (new - old);
                    bias[0] += old;
                    bias[1] += new;
                    error += new * new - old * old;
                }
            }
            if (bias[1].abs() - bias[0].abs()) * 1000 > 16 * bias_milli {
                return None;
            }
        }
    }
    Some((error, movement))
}
