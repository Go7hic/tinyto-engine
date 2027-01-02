use super::*;

#[derive(Clone, Copy)]
pub(in crate::heic) struct ProjectionGuard {
    pub(super) error_hundredths: i64,
    pub(super) structure: i64,
    pub(super) usefulness: i64,
    pub(super) coverage: usize,
    pub(super) mode: u8,
    pub(super) trace: bool,
    pub(super) suffix: bool,
}

pub(in crate::heic) fn projection_guard() -> Option<ProjectionGuard> {
    crate::scoped_once!(Option<ProjectionGuard>, || {
        let raw = crate::preset::tuning_var("R146_REFIT").ok()?;
        let mut fields = raw.split(',');
        let mut value = |max| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(0, max));
        let mut result = ProjectionGuard {
            error_hundredths: value(80)?,
            structure: value(60)?.max(1),
            usefulness: value(800)?.max(1),
            coverage: value(80)?.max(1) as usize,
            mode: 1,
            trace: crate::preset::tuning_var("R146_FORECAST_TRACE").as_deref() == Ok("1"),
            suffix: crate::preset::tuning_var("R147_SUFFIX_GUARD").as_deref() == Ok("1"),
        };
        result.mode = fields.next().and_then(|value| value.parse().ok()).unwrap_or(1) & 3;
        Some(result)
    })
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct ProjectedLuma<'a> {
    pub guard: ProjectionGuard,
    pub map: &'a [i8],
    pub stride: usize,
    pub scale: usize,
    pub poc: u8,
    pub weighted: bool,
}

impl ProjectedLuma<'_> {
    pub(super) fn bias(self, x: usize, y: usize) -> i32 {
        i32::from(self.map[y / self.scale * self.stride + x / self.scale])
    }

    pub(super) fn covered_pixels(self, [x, y]: [usize; 2], side: usize) -> usize {
        let scale = self.scale;
        (y..y + side).step_by(scale).map(|row| {
            let at = row / scale * self.stride + x / scale;
            self.map[at..at + side / scale].iter().filter(|&&bias| bias != 0).count()
        }).sum::<usize>() * scale * scale
    }
}

pub(super) struct ProjectedLumaSearch<'a> {
    pub(super) target: ProjectedLuma<'a>,
    pub(super) contexts: &'a Contexts,
    pub(super) range: u16,
    pub(super) delta: Option<i32>,
    pub(super) q: Quantization,
}

#[derive(Default)]
pub(super) struct IntraReferenceSamples(pub(super) [u32; CTU]);

impl IntraReferenceSamples {
    pub(super) fn protect(&mut self, tree: &TransformTree, [x, y]: [usize; 2], side: usize) {
        if let TransformTree::Split { children, .. } = tree {
            let half = side / 2;
            for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter()) {
                self.protect(child, [x + dx * half, y + dy * half], half);
            }
            return;
        }
        let [x, y] = [x % CTU, y % CTU];
        // The intra reference arrays can extend a block beyond the left
        // and top boundaries. Include the shared top-left corner.
        if x > 0 {
            for row in &mut self.0[y..(y + 2 * side).min(CTU)] {
                *row |= 1 << (x - 1);
            }
        }
        if y > 0 {
            let end = (x + 2 * side).min(CTU);
            let span = (u32::MAX >> (CTU - end)) & (u32::MAX << x.saturating_sub(1));
            self.0[y - 1] |= span;
        }
    }

    pub(super) fn permits<const N: usize>(
        &self, [x, y]: [usize; 2], before: &[[i32; N]; N], after: &[[i32; N]; N],
    ) -> bool {
        let [x, y] = [x % CTU, y % CTU];
        let part = u32::MAX >> (CTU - N);
        self.0[y..y + N].iter().zip(before.iter().zip(after)).all(|(&mask, (old, new))| {
            let mut used = (mask >> x) & part;
            while used != 0 {
                let column = used.trailing_zeros() as usize;
                if old[column] != new[column] {
                    return false;
                }
                used &= used - 1;
            }
            true
        })
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_projected_luma(
        &mut self, tree: &mut Tree, xy: [usize; 2], side: usize, search: &ProjectedLumaSearch<'_>,
        children_available: bool, protected: &mut IntraReferenceSamples,
    ) -> bool {
        match tree {
            Tree::Split(children) if children_available => {
                let half = side / 2;
                // Intra leaves later in coding order already used their
                // neighbors. Preserve only the samples they can reference.
                for ((dx, dy), child) in CHILDREN.into_iter().zip(children.iter_mut()).rev() {
                    if let Some(child) = child {
                        if self.refit_projected_luma(child, [xy[0] + dx * half, xy[1] + dy * half],
                            half, search, true, protected)
                        {
                            return true;
                        }
                    }
                }
            }
            Tree::Leaf(_) if search.target.guard.suffix => return true,
            Tree::Leaf(unit) => protected.protect(&unit.transform, xy, side),
            Tree::Temporal(unit) if unit.coded() && unit.partition.is_none() && unit.transform.is_none() => {
                match side {
                    32 => self.try_projected_luma::<32>(unit, xy, search, protected, Coefficients::N32),
                    16 => self.try_projected_luma::<16>(unit, xy, search, protected, Coefficients::N16),
                    8 => self.try_projected_luma::<8>(unit, xy, search, protected, Coefficients::N8),
                    _ => unreachable!(),
                }
            }
            _ => {}
        }
        false
    }

    pub(super) fn try_projected_luma<const N: usize>(
        &mut self, unit: &mut TemporalUnit, xy: [usize; 2], search: &ProjectedLumaSearch<'_>,
        protected: &IntraReferenceSamples,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) {
        let target = search.target;
        let policy = target.guard;
        let plane = &self.planes[0];
        let complete = xy[0]+N <= plane.width && xy[1]+N <= plane.height;
        let coverage = complete.then(|| target.covered_pixels(xy,N));
        if coverage.is_some_and(|n| 100 * n < policy.coverage * N * N) {
            return;
        }
        let bias: [[i32; N]; N] = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| target.bias((xy[0]+dx).min(plane.width-1), (xy[1]+dy).min(plane.height-1)))
        });
        let coverage = coverage.unwrap_or_else(|| bias.iter().flatten().filter(|&&n| n != 0).count());
        if coverage * 100 < policy.coverage * N * N {
            return;
        }
        let Some((reference, motion)) = self.inter_prediction_at(xy, N, unit) else { return; };
        let prediction = reconstruct_inter_prediction::<N, _>(plane, &reference.planes[0], xy, 0, &motion);
        let source = plane.source_block::<N>(xy[0], xy[1]);
        let previous = std::array::from_fn(|r| {
            std::array::from_fn(|c| i32::from(unit.samples[0][r*N+c]))
        });
        let adjusted = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let direction = if target.weighted {
                    (source[r][c] - previous[r][c]).signum() * i32::from(bias[r][c] != 0)
                } else {
                    bias[r][c]
                };
                (source[r][c]+direction).clamp(0,255)
            })
        });
        let q = search.q;
        let solved = solve_prediction(&adjusted, &prediction, unit.blocks[0].scan, Kind::Dct, 8,
            self.options, q.scale[0], q.lambda, wrap);
        if !solved.block.coded() && unit.blocks[1..].iter().all(|block| !block.coded()) {
            return;
        }
        let reconstructed = &solved.reconstructed;
        let mut error = 0;
        let mut alignment = 0;
        let mut weighted_improvement = 0;
        for r in 0..N {
            for c in 0..N {
                let candidate = reconstructed[r][c];
                error += i64::from(source[r][c] - candidate).pow(2);
                alignment += i64::from(adjusted[r][c] - source[r][c]) * i64::from(candidate - previous[r][c]);
                if target.weighted {
                    let gain = (source[r][c] - previous[r][c]).pow(2) - (source[r][c] - candidate).pow(2);
                    weighted_improvement += i64::from(bias[r][c]) * i64::from(gain);
                }
            }
        }
        let loss = error - unit.errors[0];
        let forecast_gain = if target.weighted { weighted_improvement } else { 2 * alignment - loss };
        if (!target.weighted && alignment <= 0) || forecast_gain <= 0 || 100 * loss > policy.error_hundredths * (N*N) as i64
            || !texture_permits(&source, &previous, reconstructed, policy.structure, 8)
            || !protected.permits(xy, &previous, reconstructed)
        {
            return;
        }

        let rate = |unit: &TemporalUnit| search.contexts.inter_residual_bits(search.range, N, unit,
            search.delta, self.options.transform_skip);
        let before = rate(unit);
        let old = std::mem::replace(&mut unit.blocks[0], solved.block);
        let change = rate(unit) - before;
        if 100 * (loss + change*q.lambda) >= forecast_gain * policy.usefulness {
            unit.blocks[0] = old;
            return;
        }
        unit.errors[0] = error;
        unit.cost += loss + change*q.lambda;
        for (out, sample) in unit.samples[0].iter_mut().zip(reconstructed.iter().flatten()) {
            *out = *sample as u8;
        }
        if policy.trace {
            eprintln!("R146_REFIT\t{}\t{}\t{}\t{N}\t{coverage}\t{change}\t{loss}\t{forecast_gain}",
                target.poc,xy[0],xy[1]);
        }
        self.write_inter_neighbours(xy, N, Some(unit));
    }
}

#[cfg(test)]
#[test]
fn projected_luma_preserves_intra_reference_extensions() {
    let mut protected = IntraReferenceSamples::default();
    protected.protect(&TransformTree::Leaf([None, None, None]), [24, 8], 4);
    let before = [[100; 8]; 8];
    let mut after = before;
    after[7][7] += 1;
    assert!(!protected.permits([16, 0], &before, &after));
    assert!(!protected.permits([24, 0], &before, &after));
    assert!(!protected.permits([16, 8], &before, &after));
    assert!(protected.permits([16, 16], &before, &after));
    assert!(protected.permits([24, 8], &before, &after));
}

impl<T: Copy + Into<i32>> Plane<'_, T> {
    pub(super) fn projected_sao(
        &self, [x,y]: [usize; 2], lambda: i64, neighbors: [Option<SampleOffset>; 2],
        merge_loss: Option<i64>, target: ProjectedLuma<'_>, baseline: (SampleOffset, Option<SaoSource>),
        contexts: &Contexts, range: u16,
    ) -> (SampleOffset, Option<SaoSource>) {
        if x + CTU > self.width || y + CTU > self.height {
            return baseline;
        }
        let coverage = target.covered_pixels([x, y], CTU);
        if 100 * coverage < target.guard.coverage * CTU * CTU {
            return baseline;
        }
        let candidate = self.sao::<true>(x, y, 8, lambda, neighbors, merge_loss, Some(target));
        if candidate == baseline {
            return baseline;
        }
        let plane: [[i32; CTU]; CTU] = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| i32::from(self.reconstructed[(y+dy)*self.stride+x+dx]))
        });
        if plane.iter().flatten().any(|&n| n < 0) {
            return baseline;
        }
        let source = self.source_block::<CTU>(x, y);
        let filter = |offset| {
            let mut out = plane;
            for row in 3..CTU-3 {
                for col in 3..CTU-3 {
                    let sample = plane[row][col];
                    let shift = match offset {
                        SampleOffset::None => 0,
                        SampleOffset::Band(start, values) => {
                            let band = ((sample as usize >> 3) + 32 - start) & 31;
                            values.get(band).copied().unwrap_or(0)
                        }
                        SampleOffset::Edge(direction, [low, near_low, near_high, high]) => {
                            let (dx,dy) = SAO_DIRECTIONS[direction];
                            let a = plane[row.wrapping_add_signed(dy)][col.wrapping_add_signed(dx)];
                            let b = plane[row.wrapping_add_signed(-dy)][col.wrapping_add_signed(-dx)];
                            let class = ((sample - a).signum() + (sample - b).signum() + 2) as usize;
                            [low, near_low, 0, near_high, high][class]
                        }
                    };
                    out[row][col] = (sample + i32::from(shift)).clamp(0, 255);
                }
            }
            out
        };
        let previous = filter(baseline.0);
        let next = filter(candidate.0);
        let mut loss = 0;
        let mut forecast_gain = 0;
        for row in 3..CTU-3 {
            for col in 3..CTU-3 {
                let [orig, old, new] = [source[row][col], previous[row][col], next[row][col]];
                let pixel_loss = (orig-new).pow(2) - (orig-old).pow(2);
                loss += i64::from(pixel_loss);
                forecast_gain += if target.weighted {
                    -i64::from(target.bias(x+col,y+row) * pixel_loss)
                } else {
                    i64::from(2 * target.bias(x+col,y+row) * (new-old))
                };
            }
        }
        if forecast_gain <= 0 || 100 * loss > target.guard.error_hundredths * (CTU*CTU) as i64
            || !texture_permits(&source, &previous, &next, target.guard.structure, 8)
        {
            return baseline;
        }
        let bits = |(offset, merge)| {
            let mut snapshot = contexts.residual_snapshot();
            let mut counter = Cabac::counter(range);
            snapshot.sao(&mut counter, x, y, offset, 8, merge);
            counter.rounded_bits(range)
        };
        let delta = bits(candidate)-bits(baseline);
        if 100 * (loss + delta*lambda) >= forecast_gain * target.guard.usefulness {
            return baseline;
        }
        if target.guard.trace {
            eprintln!("R146_SAO\t{}\t{x}\t{y}\t{coverage}\t{delta}\t{loss}\t{forecast_gain}",target.poc);
        }
        candidate
    }
}
