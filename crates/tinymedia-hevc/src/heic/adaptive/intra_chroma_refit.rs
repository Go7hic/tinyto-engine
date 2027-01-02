use super::*;

pub(super) struct IntraChromaRefit {
    pub(super) policy: ChromaResidualPolicy,
    pub(super) picture_loss: i64,
    pub(super) used: [i64; 2],
    pub(super) trace: bool,
    pub(super) shadow: bool,
    pub(super) poc: u8,
}

impl IntraChromaRefit {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<Self> {
        let policy = ChromaResidualPolicy::for_role(role)
            .filter(|policy| policy.late && policy.scope & 2 != 0 && chroma_rd_picture_allowed(poc))?;
        Some(Self {
            policy, picture_loss: chroma_rd_picture_loss(), used: [0; 2], poc,
            trace: crate::preset::tuning_var_os("R236_CHROMA_TRACE").is_some(),
            shadow: crate::preset::tuning_var_os("R236_CHROMA_SHADOW").is_some(),
        })
    }
}

pub(super) fn intra_transform_leaf(tree: &mut Tree, child: Option<usize>)
    -> Option<(&mut CodingUnit, u8)>
{
    let node = if let Some(i) = child {
        let Tree::Split(children) = tree else { return None; };
        children[i].as_deref_mut()?
    } else {
        tree
    };
    let Tree::Leaf(unit) = node else { return None; };
    let LumaModes::Whole(mode) = unit.luma else { return None; };
    matches!(unit.transform, TransformTree::Leaf(_))
        .then_some((unit, mode.value))
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn intra_chroma_candidate<const N: usize>(
        &self, c: usize, xy: [usize; 2], mode: u8, block: &Block, q: Quantization,
        original: &[[i32; N]; N], contexts: &Contexts, range: u16, old_error: i64,
        policy: ChromaResidualPolicy, boundary: bool,
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) -> Option<SolvedBlock<N>> {
        if block.skip || N < policy.minimum_side {
            return None;
        }
        let [x, y] = xy.map(|value| value / 2);
        let plane = &self.planes[c];
        let old = std::array::from_fn(|dy| std::array::from_fn(|dx| {
            i32::from(plane.reconstructed[(y + dy) * plane.stride + x + dx])
        }));
        let source = plane.source_block::<N>(x, y);
        let predicted = plane.references(x, y, N, 8).prediction(mode, false, 8).block::<N>();
        let options = AdaptiveOptions { scaling: self.options.video_scaling.list(true, true), ..self.options };
        let active = approximate_coefficient_bits(original);
        let mut reconstructed = transform::inverse_candidate(
            original, q.scale[c], Kind::Dct, 8, options.scaling, active, options.inverse_search,
        );
        let distortion = reconstruct_distortion(&mut reconstructed, &predicted, &source, 8);
        if reconstructed != old || distortion != old_error {
            return None;
        }
        let residual = std::array::from_fn(|y| std::array::from_fn(|x| source[y][x] - predicted[y][x]));
        let current = SolvedBlock { cost: 0, distortion, block: block.clone(), reconstructed };
        let trial = search_chroma_residual(
            &source, &predicted, &residual, original, &current,
            options, q.scale[c], q.lambda, i64::MAX, wrap, policy, Some((contexts.residuals[1], range)),
        )?;
        if boundary && (trial.reconstructed[N-1] != old[N-1]
            || (0..N).any(|row| trial.reconstructed[row][N-1] != old[row][N-1]))
        {
            return None;
        }
        Some(trial)
    }

    pub(super) fn refit_intra_chroma(
        &mut self, tree: &mut Tree, origin: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, fit: &mut IntraChromaRefit,
    ) {
        let split = matches!(tree, Tree::Split(_));
        let side = if split { CTU / 2 } else { CTU };
        for i in 0..if split { 4 } else { 1 } {
            let child = split.then_some(i);
            let boundary = match tree {
                Tree::Split(children) => children[i+1..].iter().flatten().any(|unit| contains_intra(unit)),
                _ => false,
            };
            let xy = if split {
                let (dx, dy) = CHILDREN[i];
                [origin[0] + dx * side, origin[1] + dy * side]
            } else { origin };
            if side == CTU {
                self.late_intra_chroma_unit(tree, origin, xy, child, q, contexts, range, delta,
                    fit, boundary, Coefficients::N16, |coeff| match coeff {
                        Coefficients::N16(levels) => Some(levels), _ => None,
                    });
            } else {
                self.late_intra_chroma_unit(tree, origin, xy, child, q, contexts, range, delta,
                    fit, boundary, Coefficients::N8, |coeff| match coeff {
                        Coefficients::N8(levels) => Some(levels), _ => None,
                    });
            }
        }
    }

    pub(super) fn late_intra_chroma_unit<const N: usize>(
        &mut self, tree: &mut Tree, origin: [usize; 2], xy: [usize; 2], child: Option<usize>,
        q: Quantization, contexts: &Contexts, range: u16, delta: Option<i32>,
        fit: &mut IntraChromaRefit, boundary: bool, wrap: fn(CoeffBuf<N>) -> Coefficients,
        extract: fn(&Coefficients) -> Option<&[[i32; N]; N]>,
    ) {
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, origin, CTU, tree, delta)
        };
        #[cfg(r367_chroma_rate_cache)]
        let use_cached_rate = child.is_none() && reuse_chroma_tree_rate();
        #[cfg(not(r367_chroma_rate_cache))]
        let use_cached_rate = false;
        let mut coded_bits = None;
        for c in 1..3 {
            let Some((unit, luma)) = intra_transform_leaf(tree, child) else { return; };
            let TransformTree::Leaf(blocks) = &unit.transform else { unreachable!(); };
            let Some((block, levels)) = blocks[c].as_ref().and_then(|block| {
                Some((block, extract(block.coefficients.as_ref()?)?))
            }) else { continue; };
            let before = unit.errors[c];
            let Some(trial) = self.intra_chroma_candidate(
                c, xy, chroma_mode(luma, unit.explicit_chroma), block, q,
                levels, contexts, range, before, fit.policy, boundary, wrap,
            ) else { continue; };
            if !trial.block.coded() && !(0..3).any(|i| i != c && blocks[i].as_ref().is_some_and(Block::coded)) {
                continue;
            }
            let [x, y] = xy.map(|value| value / 2);
            let error = trial.distortion - before;
            let budget = (y * self.planes[c].width + (x + N) * N) as i64 * fit.picture_loss / 1000;
            if fit.used[c-1] + error > budget {
                continue;
            }
            // A whole intra unit has fixed luma signalling and no motion state.
            // The accepted trial's bit count is the next component's baseline.
            let initial = coded_bits.unwrap_or_else(|| count(self, tree));
            let replace = |tree: &mut Tree, block| {
                let (unit, _) = intra_transform_leaf(tree, child).unwrap();
                let TransformTree::Leaf(blocks) = &mut unit.transform else { unreachable!(); };
                blocks[c].replace(block).unwrap()
            };
            let old = replace(tree, trial.block);
            let trial_bits = count(self, tree);
            let saving = initial - trial_bits;
            let commit = saving > 0 && 100 * error < saving * q.lambda * fit.policy.rate_percent;
            if use_cached_rate {
                coded_bits = Some(if commit && !fit.shadow { trial_bits } else { initial });
            }
            if fit.trace {
                eprintln!("R236_LATE_INTRA\t{}\t{}\t{}\t{N}\t{c}\t{saving}\t{error}\t{}",
                          fit.poc, xy[0], xy[1], u8::from(commit));
            }
            if commit && !fit.shadow {
                fit.used[c-1] += error;
                intra_transform_leaf(tree, child).unwrap().0.errors[c] = trial.distortion;
                self.planes[c].set_block(x, y, &trial.reconstructed);
            } else {
                replace(tree, old);
            }
        }
    }
}

#[cfg(r367_chroma_rate_cache)]
pub(super) fn reuse_chroma_tree_rate() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R367_REUSE_CHROMA_COUNT").as_deref() == Ok("1"))
}
