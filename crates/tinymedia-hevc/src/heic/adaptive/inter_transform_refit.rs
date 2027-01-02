use super::*;

#[derive(Clone, Copy)]
pub(super) struct TransformRefitPolicy {
    pub(super) roles: u8,
    pub(super) shapes: u8,
    pub(super) minimum_bits: i64,
    pub(super) local_loss: i64,
    pub(super) structure: i64,
    pub(super) picture_loss: i64,
}

pub(super) struct TransformRefit {
    pub(super) policy: TransformRefitPolicy,
    pub(super) zero: Option<TransformOmission>,
    pub(super) levels: Option<InterLevelSelection>,
    pub(super) used: [i64; 3],
    pub(super) width: usize,
    pub(super) trace: bool,
    pub(super) shadow: bool,
    pub(super) poc: u8,
}

impl TransformRefit {
    pub(super) fn new(role: u8, poc: u8, width: usize) -> Option<Self> {
        let policy = (&crate::scoped_once!(Option<TransformRefitPolicy>, || {
                let value = crate::preset::tuning_var("R149_TRANSFORM_REFIT").ok()?;
                let mut fields = value.split(',');
                let roles = fields.next()?.parse::<u8>().ok()? & 14;
                let shapes = fields.next()?.parse::<u8>().ok()? & 31;
                let mut number = |limit| {
                    fields
                        .next()?
                        .parse::<i64>()
                        .ok()
                        .map(|v| v.clamp(0, limit))
                };
                Some(TransformRefitPolicy {
                    roles,
                    shapes,
                    minimum_bits: number(512)?.max(1),
                    local_loss: number(1000)?,
                    structure: number(50)?.max(1),
                    picture_loss: number(64)?,
                })
            }))
            .filter(|p| p.roles & role != 0 && p.shapes != 0)?;
        let trace = crate::preset::tuning_var("R149_TRANSFORM_TRACE").as_deref() == Ok("1");
        let shadow = crate::preset::tuning_var("R149_TRANSFORM_SHADOW").as_deref() == Ok("1");
        Some(Self {
            policy,
            zero: None,
            levels: None,
            used: [0; 3],
            width,
            trace,
            shadow,
            poc,
        })
    }

    pub(super) fn permits(&self, xy: [usize; 2], side: usize, loss: [i64; 3], ss: [i64; 2]) -> bool {
        let area = (side * side) as i64;
        let progress = (xy[1] * self.width + (xy[0] + side) * side) as i64;
        let [structure_sum, structure_peak] = ss;
        let budget = self.policy.structure * 200;
        structure_peak <= 3 * budget
            && structure_sum <= budget * area / 64
            && loss
                .into_iter()
                .zip(self.used)
                .enumerate()
                .all(|(i, (change, used))| {
                    let scale = if i == 0 { 1024 } else { 4096 };
                    change <= area * self.policy.local_loss / scale
                        && used + change <= progress * self.policy.picture_loss / scale
                })
    }
}

#[derive(Clone, Copy)]
pub(super) struct InterLevelSelection {
    pub(super) minimum_side: usize,
    pub(super) rate: i64,
    pub(super) chroma: bool,
    pub(super) spans: [u32; 2],
    pub(super) path: InterLevelPath,
    pub(super) split_luma: SplitLumaMode,
    pub(super) split_b: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SplitLumaMode {
    Off,
    Also,
    Only,
}

#[derive(Clone, Copy)]
pub(super) enum InterLevelPath {
    Baseline,
    Context(usize),
    Trellis(usize),
    Live(crate::heic::residual::LiveTrellis),
    Chroma(ChromaRefitPolicy),
}

pub(super) fn compare_levels_at_fixed_qp() -> bool {
    crate::scoped_once!(bool, || {
        matched_video_qp().is_some()
            && crate::preset::tuning_var("R190_MATCHED_LEVELS").as_deref() == Ok("1")
    })
}

impl TransformRefit {
    #[cfg(r293_residual_frontier)]
    pub(super) fn for_budgeted_levels(role: u8, poc: u8, width: usize) -> Option<Self> {
        type Policy = (TransformRefitPolicy, InterLevelSelection);
        type Settings = (Option<(Policy, Option<Vec<u8>>)>, Vec<(u8, Policy)>);
        let parse = |value: &str, mode: &str, ordinary: bool| {
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let minimum_side = match fields.next()? {
                "16" => 16,
                "32" => 32,
                _ => return None,
            };
            let mut number = |min, max| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(min, max));
            let rate = number(1, 400)?;
            let policy = TransformRefitPolicy {
                roles, shapes: 0, minimum_bits: number(1, 512)?, local_loss: number(0, 4096)?,
                structure: number(1, 50)?, picture_loss: number(0, 512)?,
            };
            let budget = number(0, policy.local_loss)?;
            let trellis = crate::heic::residual::LiveTrellis::setting()?;
            let path = InterLevelPath::Live(if ordinary {
                trellis
            } else {
                trellis.with_error_budget(budget)
            });
            let split_luma = match mode {
                "also" => SplitLumaMode::Also,
                "only" => SplitLumaMode::Only,
                _ => SplitLumaMode::Off,
            };
            Some((policy, InterLevelSelection {
                minimum_side, rate, chroma: false, spans: [0, u32::MAX], path, split_luma,
                split_b: split_luma != SplitLumaMode::Off,
            }))
        };
        let (default, specific) = (&crate::scoped_once!(Settings, || {
            let default = crate::preset::tuning_var("R293_LEVELS").ok().and_then(|value| {
                let split = crate::preset::tuning_var("R293_SPLIT").unwrap_or_default();
                let policy = parse(&value, &split, crate::preset::tuning_var_os("R293_ORDINARY").is_some())?;
                let pictures = crate::preset::tuning_var("R293_PICTURES").ok().map(|value| {
                    value.split(',').map(|item| item.parse().expect("budgeted residual picture")).collect()
                });
                Some((policy, pictures))
            });
            let mut specific = Vec::new();
            if let Ok(value) = crate::preset::tuning_var("R293_PICTURE_LEVELS") {
                for entry in value.split(';').filter(|entry| !entry.is_empty()) {
                    let (poc, settings) = entry.split_once('=').expect("picture and residual settings");
                    let mut fields = settings.split('|');
                    let policy = parse(fields.next().unwrap(), fields.next().unwrap_or(""),
                                       fields.next() == Some("ordinary")).expect("picture residual policy");
                    specific.push((poc.parse().expect("residual picture order count"), policy));
                }
            }
            (default, specific)
        }));
        let (policy, levels) = specific.iter().find_map(|(picture, policy)| (*picture == poc).then_some(policy))
            .or_else(|| default.as_ref().and_then(|(policy, pictures)|
                pictures.as_ref().is_none_or(|allowed| allowed.contains(&poc)).then_some(policy)))?;
        (policy.roles & role != 0).then(|| Self {
            policy: *policy, zero: None, levels: Some(*levels), used: [0; 3], width, poc,
            trace: crate::preset::tuning_var_os("R293_TRACE").is_some(), shadow: false,
        })
    }

    pub(super) fn for_chroma_rd(role: u8, poc: u8, width: usize) -> Option<Self> {
        let chroma = ChromaRefitPolicy::for_picture(role, poc)?;
        let solver = chroma.solver;
        Some(Self {
            policy: TransformRefitPolicy {
                roles: role, shapes: 0, minimum_bits: 1, structure: 12,
                local_loss: solver.loss_milli * 1024 / 1000, picture_loss: chroma.picture_loss * 1024 / 1000,
            },
            zero: None,
            levels: Some(InterLevelSelection {
                minimum_side: (solver.minimum_side * 2).max(16), rate: solver.rate_percent,
                chroma: true, spans: [0, u32::MAX], path: InterLevelPath::Chroma(chroma),
                split_luma: SplitLumaMode::Off, split_b: false,
            }),
            used: [0; 3], width, poc,
            trace: crate::preset::tuning_var_os("R236_CHROMA_TRACE").is_some(),
            shadow: crate::preset::tuning_var_os("R236_CHROMA_SHADOW").is_some(),
        })
    }

    pub(super) fn for_inter_levels(role: u8, poc: u8, width: usize, span: u32, chroma: bool, late: bool) -> Option<Self> {
        type Policy = (TransformRefitPolicy, InterLevelSelection);
        let policies = (&crate::scoped_once!([Option<Policy>; 4], || ["R171_INTER_LEVELS", "R183_CHROMA_LEVELS", "R190_ANCHOR_LEVELS", "R233_LATE_LEVELS"].map(|key| {
                let chroma = key == "R183_CHROMA_LEVELS";
                let value = crate::preset::tuning_var(key).ok()?;
                let mut fields = value.split(',');
                let roles = fields.next()?.parse::<u8>().ok()? & 14;
                let minimum_side = match fields.next()? {
                    "16" => 16,
                    "32" => 32,
                    _ => return None,
                };
                let mut number = |min, max| {
                    fields.next()?.parse::<i64>().ok().map(|v| v.clamp(min, max))
                };
                let rate = number(1, 400)?;
                let policy = TransformRefitPolicy {
                    roles,
                    shapes: 0,
                    minimum_bits: number(1, 512)?,
                    local_loss: number(0, 4096)?,
                    structure: number(1, 50)?,
                    picture_loss: number(0, 512)?,
                };
                let spans = match fields.next() {
                    None => [0, u32::MAX],
                    Some(first) => [first.parse().ok()?, fields.next()?.parse().ok()?],
                };
                let path = if key == "R233_LATE_LEVELS" {
                    InterLevelPath::Live(crate::heic::residual::LiveTrellis::setting()?)
                } else { (key == "R190_ANCHOR_LEVELS").then(|| {
                    let value = crate::preset::tuning_var("R190_LEVEL_PATH").ok()?;
                    let (name, count) = value.split_once(',')?;
                    let count = count.parse::<usize>().ok()?.clamp(1, 4);
                    match name {
                        "context" => Some(InterLevelPath::Context(count)),
                        "trellis" => Some(InterLevelPath::Trellis(count)),
                        _ => None,
                    }
                }).flatten().unwrap_or(InterLevelPath::Baseline) };
                let split_luma = if matches!(path, InterLevelPath::Live(_)) && roles == 2 {
                    match crate::preset::tuning_var("R241_SPLIT_LEVELS").as_deref() {
                        Ok("also") => SplitLumaMode::Also,
                        Ok("only") => SplitLumaMode::Only,
                        _ => SplitLumaMode::Off,
                    }
                } else {
                    SplitLumaMode::Off
                };
                Some((policy, InterLevelSelection { minimum_side, rate, chroma, spans, path, split_luma, split_b: false }))
            })));
        let applies = |(policy, levels): &Policy| {
            policy.roles & role != 0 && (levels.spans[0]..=levels.spans[1]).contains(&span)
        };
        let override_policy = (!chroma && role == 2).then_some(policies[2]).flatten();
        let (policy, levels) = if late {
            if !late_level_pictures(poc) {
                return None;
            }
            policies[3].filter(applies)
        } else {
            override_policy.filter(applies)
                .or_else(|| policies[usize::from(chroma)].filter(applies))
        }?;
        let trace_key = if late { "R233_LATE_TRACE" } else if chroma { "R183_CHROMA_TRACE" } else { "R171_LEVEL_TRACE" };
        let shadow_key = if late { "R233_LATE_SHADOW" } else if chroma { "R183_CHROMA_SHADOW" } else { "R171_LEVEL_SHADOW" };
        Some(Self {
            policy,
            zero: None,
            levels: Some(levels),
            used: [0; 3],
            width,
            trace: crate::preset::tuning_var(trace_key).as_deref() == Ok("1"),
            shadow: crate::preset::tuning_var(shadow_key).as_deref() == Ok("1"),
            poc,
        })
    }
}

pub(super) fn late_level_pictures(poc: u8) -> bool {
    (&crate::scoped_once!(Option<Vec<u8>>, || {
        let value = crate::preset::tuning_var("R233_LATE_PICTURES").ok()?;
        Some(value.split(',').map(|position| position.parse().expect("late level picture")).collect())
    })).as_ref().is_none_or(|positions| positions.contains(&poc))
}

pub(super) struct TransformRefitCandidate {
    pub(super) unit: Box<TemporalUnit>,
    pub(super) qp: u8,
    pub(super) structure: [i64; 2],
}

pub(super) struct SplitLumaFit {
    pub(super) search: crate::heic::residual::ResidualGroupSearch,
    pub(super) trellis: crate::heic::residual::LiveTrellis,
    pub(super) scale: i32,
    pub(super) scaling: transform::ScalingList,
    pub(super) inverse_search: transform::InverseSearch,
    pub(super) loss_milli: i64,
}

impl SplitLumaFit {
    pub(super) fn refit_leaf<const N: usize, const H: usize>(
        &self, plane: &BudgetPlane<N>, samples: &mut [u8], [x, y]: [usize; 2],
        levels: &mut [[i32; H]; H], scan: Scan,
    ) -> Option<(i64, bool)> {
        if levels.iter().flatten().filter(|&&level| level != 0).take(2).count() < 2 {
            return None;
        }
        let residual = std::array::from_fn(|dy| std::array::from_fn(|dx| {
            plane.source[y + dy][x + dx] - plane.predicted[y + dy][x + dx]
        }));
        let transformed = transform::forward_inter_dct(residual);
        let step = 64 * H as i64 * i64::from(self.scale);
        let refined = self.search.live_trellis(&transformed, levels, step, self.scaling, scan, self.trellis)?;
        let pixels = |coefficients: &[[i32; H]; H]| {
            let active = approximate_coefficient_bits(coefficients);
            let reconstructed = transform::inverse_candidate(
                coefficients, self.scale, Kind::Dct, 8, self.scaling, active, self.inverse_search,
            );
            std::array::from_fn::<_, H, _>(|dy| std::array::from_fn::<_, H, _>(|dx| {
                (reconstructed[dy][dx] + plane.predicted[y + dy][x + dx]).clamp(0, 255) as u8
            }))
        };
        let before = pixels(levels);
        let after = pixels(&refined);
        let mut loss = 0;
        for dy in 0..H {
            let at = (y + dy) * N + x;
            if before[dy] != samples[at..at + H] {
                return None;
            }
            for dx in 0..H {
                let target = plane.source[y + dy][x + dx];
                loss += i64::from(target - i32::from(after[dy][dx])).pow(2)
                    - i64::from(target - i32::from(before[dy][dx])).pow(2);
            }
        }
        if loss > (H * H) as i64 * self.loss_milli / 1024 {
            return None;
        }
        for (dy, row) in after.iter().enumerate() {
            let at = (y + dy) * N + x;
            samples[at..at + H].copy_from_slice(row);
        }
        *levels = refined;
        Some((loss, refined.iter().flatten().any(|&level| level != 0)))
    }

    pub(super) fn refit<const N: usize>(
        &self, plane: &BudgetPlane<N>, tree: &mut TransformTree, samples: &mut [u8],
        [x, y]: [usize; 2], side: usize,
    ) -> Option<i64> {
        match tree {
            TransformTree::Leaf(blocks) => {
                let block = blocks[0].as_mut().filter(|block| !block.skip)?;
                let levels = block.coefficients.as_mut()?;
                let (change, coded) = match levels {
                    Coefficients::N8(levels) => self.refit_leaf(plane, samples, [x, y], levels, block.scan),
                    Coefficients::N16(levels) => self.refit_leaf(plane, samples, [x, y], levels, block.scan),
                    _ => None,
                }?;
                if !coded {
                    block.coefficients = None;
                }
                Some(change)
            }
            TransformTree::Split { children, .. } => {
                let half = side / 2;
                CHILDREN.into_iter().zip(children.iter_mut()).filter_map(|((dx, dy), child)| {
                    self.refit(plane, child, samples, [x + dx * half, y + dy * half], half)
                }).fold(None, |total, value| Some(total.unwrap_or(0) + value))
            }
        }
    }
}

pub(super) struct SplitChromaFit {
    pub(super) component: usize,
    pub(super) policy: ChromaResidualPolicy,
    pub(super) q: Quantization,
    pub(super) options: AdaptiveOptions,
    pub(super) seed: (ResidualContexts, u16),
}

impl SplitChromaFit {
    pub(super) fn refit_block<const N: usize, const H: usize>(
        &self, plane: &BudgetPlane<N>, block: &mut Block, samples: &mut [u8], [x, y]: [usize; 2],
        original: &[[i32; H]; H], wrap: fn(CoeffBuf<H>) -> Coefficients,
    ) -> Option<i64> {
        if H < self.policy.minimum_side {
            return None;
        }
        let crop = |pixels: &[[i32; N]; N]| {
            std::array::from_fn::<_, H, _>(|row| std::array::from_fn(|col| pixels[y + row][x + col]))
        };
        let source = crop(&plane.source);
        let predicted = crop(&plane.predicted);
        let active = approximate_coefficient_bits(original);
        let scale = self.q.scale[self.component];
        let mut pixels = transform::inverse_candidate(
            original, scale, Kind::Dct, 8, self.options.scaling, active, self.options.inverse_search,
        );
        let distortion = reconstruct_distortion(&mut pixels, &predicted, &source, 8);
        if !pixels.iter().enumerate().all(|(row, tile)| {
            tile.iter().zip(&samples[(y + row) * N + x..][..H])
                .all(|(&a, &b)| a == i32::from(b))
        }) {
            return None;
        }
        let residual = std::array::from_fn(|row| {
            std::array::from_fn(|col| source[row][col] - predicted[row][col])
        });
        let solved = SolvedBlock {
            cost: distortion, distortion, reconstructed: pixels, block: block.clone(),
        };
        let trial = search_chroma_residual(
            &source, &predicted, &residual, original, &solved, self.options, scale, self.q.lambda,
            i64::MAX, wrap, self.policy, Some(self.seed),
        )?;
        for (row, tile) in trial.reconstructed.iter().enumerate() {
            let start = (y + row) * N + x;
            samples[start..start + H].copy_from_slice(&tile.map(|sample| sample as u8));
        }
        *block = trial.block;
        Some(trial.distortion - distortion)
    }

    pub(super) fn refit<const N: usize>(
        &self, plane: &BudgetPlane<N>, tree: &mut TransformTree, samples: &mut [u8],
        [x, y]: [usize; 2], side: usize,
    ) -> Option<i64> {
        let block = match tree {
            TransformTree::Leaf(blocks) => blocks[self.component].as_mut(),
            TransformTree::Split { children, .. } if side > 4 => {
                let half = side / 2;
                return CHILDREN.into_iter().zip(children.iter_mut()).filter_map(|((dx, dy), child)| {
                    self.refit(plane, child, samples, [x + dx * half, y + dy * half], half)
                }).fold(None, |total, loss| Some(total.unwrap_or(0) + loss));
            }
            TransformTree::Split { chroma, .. } => chroma[self.component - 1].as_mut(),
        }?;
        if block.skip {
            return None;
        }
        // Take the levels while the candidate is tested, keeping the block and
        // its saved samples intact if a valid reconstruction cannot be obtained.
        let levels = block.coefficients.take()?;
        let change = match &levels {
            Coefficients::N4(values) if side == 4 =>
                self.refit_block(plane, block, samples, [x, y], values, Coefficients::N4),
            Coefficients::N8(values) if side == 8 =>
                self.refit_block(plane, block, samples, [x, y], values, Coefficients::N8),
            _ => None,
        };
        if change.is_none() {
            block.coefficients = Some(levels);
        }
        change
    }
}

impl<const N: usize> BudgetPlane<N> {
    pub(super) fn quadrant<const H: usize>(&self, dx: usize, dy: usize) -> BudgetPlane<H> {
        debug_assert_eq!(H * 2, N);
        let crop = |pixels: &[[i32; N]; N]| {
            std::array::from_fn(|y| std::array::from_fn(|x| pixels[dy * H + y][dx * H + x]))
        };
        BudgetPlane::new(crop(&self.source), crop(&self.predicted))
    }
}

impl<const N: usize, const C: usize> InterBudgetPlanes<N, C> {
    pub(super) fn split_transform<const H: usize, const K: usize>(
        &self,
        q: Quantization,
        options: AdaptiveOptions,
        motion: BudgetMotion,
        luma: fn(CoeffBuf<H>) -> Coefficients,
        chroma: fn(CoeffBuf<K>) -> Coefficients,
        maximum_errors: Option<[i64; 3]>,
    ) -> Option<TemporalUnit> {
        self.split_transform_with(q, options, motion, luma, chroma, maximum_errors, |_, part| part)
    }

    pub(super) fn split_transform_with<const H: usize, const K: usize>(
        &self,
        q: Quantization,
        options: AdaptiveOptions,
        motion: BudgetMotion,
        luma: fn(CoeffBuf<H>) -> Coefficients,
        chroma: fn(CoeffBuf<K>) -> Coefficients,
        maximum_errors: Option<[i64; 3]>,
        refine: impl Fn(&InterBudgetPlanes<H, K>, TemporalUnit) -> TemporalUnit,
    ) -> Option<TemporalUnit> {
        let mut errors = [0; 3];
        let mut samples = [vec![0; N * N], vec![0; C * C], vec![0; C * C]];
        let mut coded = false;
        let mut cost = 0;
        let mut children = [None, None, None, None];
        for ((dx, dy), child) in CHILDREN.into_iter().zip(&mut children) {
            let planes = InterBudgetPlanes {
                y: self.y.quadrant::<H>(dx, dy),
                cb: self.cb.quadrant::<K>(dx, dy),
                cr: self.cr.quadrant::<K>(dx, dy),
            };
            let part = if let Some(limits) = maximum_errors {
                let luma = planes.y.solve(q, 0, options, luma);
                if errors[0] + luma.2 > limits[0] {
                    return None;
                }
                planes.solve_from_luma(q, options, motion, luma, chroma)
            } else {
                planes.solve(q, options, motion, luma, chroma)
            };
            let part = refine(&planes, part);
            if maximum_errors.is_some_and(|limit|
                (1..3).any(|c| errors[c] + part.errors[c] > limit[c]))
            {
                return None;
            }
            coded |= part.coded();
            cost += part.cost;
            for c in 0..3 {
                errors[c] += part.errors[c];
                let (width, stride) = if c == 0 { (H, N) } else { (K, C) };
                let origin = (dy * stride + dx) * width;
                for (y, pixels) in part.samples[c].chunks_exact(width).enumerate() {
                    samples[c][origin + y * stride..origin + y * stride + width]
                        .copy_from_slice(pixels);
                }
            }
            *child = Some(part.transform.map_or_else(|| TransformTree::Leaf(part.blocks.map(Some)), |tree| *tree));
        }
        coded.then(|| TemporalUnit {
            b_rectangles: None,
            vector: motion.past.vector,
            older: motion.past.older,
            future: motion.between.vectors[1],
            lists: motion.between.lists,
            b_indices: motion.between.indices,
            blocks: std::array::from_fn(|_| Block {
                coefficients: None,
                scan: Scan::Diagonal,
                skip: false,
            }),
            samples,
            errors,
            cost,
            partition: None,
            transform: Some(Box::new(TransformTree::Split {
                children: Box::new(children.map(Option::unwrap)),
                chroma: [None, None],
            })),
        })
    }
}

pub(super) fn transform_refit_leaf(tree: &mut Tree, group: Option<usize>) -> Option<&mut Box<TemporalUnit>> {
    let leaf = match group {
        Some(index) => match tree {
            Tree::Split(children) => children[index].as_deref_mut()?,
            _ => return None,
        },
        None => tree,
    };
    match leaf {
        Tree::Temporal(unit) if unit.partition.is_none() => Some(unit),
        _ => None,
    }
}

pub(super) fn contains_intra(tree: &Tree) -> bool {
    match tree {
        Tree::Leaf(_) => true,
        Tree::Split(children) => children.iter().flatten().any(|c| contains_intra(c)),
        _ => false,
    }
}

pub(super) fn preserves_intra_boundary(
    original: &TemporalUnit,
    candidate: &TemporalUnit,
    side: usize,
) -> bool {
    original
        .samples
        .iter()
        .zip(&candidate.samples)
        .enumerate()
        .all(|(c, (a, b))| {
            let n = side >> usize::from(c != 0);
            a[a.len() - n..] == b[b.len() - n..]
                && a.chunks_exact(n)
                    .zip(b.chunks_exact(n))
                    .all(|(a, b)| a[n - 1] == b[n - 1])
        })
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn split_chroma_candidates<const N: usize>(
        &self, unit: &TemporalUnit, xy: [usize; 2], q: Quantization, qp: u8,
        chroma: ChromaRefitPolicy, contexts: &Contexts, range: u16,
    ) -> Vec<TransformRefitCandidate> {
        let Some((reference, motion)) = self.inter_prediction_at(xy, N * 2, unit) else {
            return Vec::new();
        };
        let mut candidates = Vec::new();
        for component in (1..3).filter(|&component| chroma.includes(component)) {
            if !unit.transform.as_ref().is_some_and(|tree| tree.coded(component)) {
                continue;
            }
            let fit = SplitChromaFit {
                component, policy: chroma.solver, q, seed: (contexts.residuals[1], range),
                options: AdaptiveOptions {
                    scaling: self.options.video_scaling.list(false, true), ..self.options
                },
            };
            let plane = self.budget_plane::<N>(xy, component, reference, &motion);
            let mut trial = Box::new(unit.clone());
            let tree = trial.transform.as_deref_mut().unwrap();
            if let Some(loss) = fit.refit(&plane, tree, &mut trial.samples[component], [0, 0], N) {
                if trial.coded() {
                    trial.errors[component] += loss;
                    let structure = luma_structure_loss(
                        &plane.source, &unit.samples[component], &trial.samples[component],
                    );
                    candidates.push(TransformRefitCandidate { unit: trial, qp, structure });
                }
            }
        }
        candidates
    }

    pub(super) fn inter_split_level_candidate<const N: usize>(
        &self, unit: &TemporalUnit, xy: [usize; 2], q: Quantization, qp: u8,
        selection: InterLevelSelection, refit: &TransformRefit, contexts: &Contexts, range: u16,
    ) -> Option<TransformRefitCandidate> {
        let InterLevelPath::Live(trellis) = selection.path else { return None; };
        if self.bidirectional && !selection.split_b
            || N < selection.minimum_side || !unit.transform.as_ref()?.coded(0) {
            return None;
        }
        let (reference, motion) = self.inter_prediction_at(xy, N, unit)?;
        let plane = self.budget_plane::<N>(xy, 0, reference, &motion);
        let fit = SplitLumaFit {
            search: crate::heic::residual::ResidualGroupSearch {
                contexts: contexts.residuals[0], range, luma: true, strength: selection.rate, lambda: q.lambda,
            },
            trellis,
            scale: q.scale[0],
            scaling: self.options.video_scaling.list(false, false),
            inverse_search: self.options.inverse_search,
            loss_milli: refit.policy.local_loss,
        };
        let mut trial = Box::new(unit.clone());
        let tree = trial.transform.as_deref_mut().unwrap();
        trial.errors[0] += fit.refit(&plane, tree, &mut trial.samples[0], [0, 0], N)?;
        // An inter unit with no residual cannot signal a transform tree.
        if !(0..3).any(|component| tree.coded(component)) {
            trial.transform = None;
            for block in &mut trial.blocks {
                block.coefficients = None;
            }
        }
        let structure = luma_structure_loss(&plane.source, &unit.samples[0], &trial.samples[0]);
        Some(TransformRefitCandidate { unit: trial, qp, structure })
    }

    pub(super) fn inter_level_candidate<const N: usize>(
        &self,
        unit: &TemporalUnit,
        component: usize,
        xy: [usize; 2],
        q: Quantization,
        qp: u8,
        selection: InterLevelSelection,
        contexts: &Contexts,
        range: u16,
        original: &[[i32; N]; N],
        wrap: fn(CoeffBuf<N>) -> Coefficients,
    ) -> Option<TransformRefitCandidate> {
        let chroma = component != 0;
        let subsample = usize::from(chroma);
        let side = N << subsample;
        let block = &unit.blocks[component];
        let minimum_levels = if matches!(selection.path, InterLevelPath::Chroma(_)) {
            1
        } else if chroma || matches!(selection.path, InterLevelPath::Live(_)) { 2 } else { 5 };
        if block.skip || side < selection.minimum_side
            || original.iter().flatten().filter(|&&level| level != 0)
                .take(minimum_levels).count() < minimum_levels
        {
            return None;
        }
        let (reference, motion) = self.inter_prediction_at(xy, side, unit)?;
        let plane = &self.planes[component];
        let pos = xy.map(|x| x >> subsample);
        let source = plane.source_block::<N>(pos[0], pos[1]);
        let predicted = reconstruct_inter_prediction::<N, _>(
            plane, &reference.planes[component], pos, component, &motion,
        );
        let scaling = self.options.video_scaling.list(false, chroma);
        let reconstruct = |levels: &[[i32; N]; N]| {
            let active = levels.iter().flatten()
                .filter_map(|level| level.unsigned_abs().checked_ilog2())
                .map(|log| i64::from(log + 3)).sum();
            let inverse = transform::inverse_candidate(levels, q.scale[component], Kind::Dct, 8, scaling,
                active, self.options.inverse_search);
            std::array::from_fn::<_, N, _>(|y| {
                std::array::from_fn::<_, N, _>(|x| (inverse[y][x] + predicted[y][x]).clamp(0, 255) as u8)
            })
        };
        if let InterLevelPath::Chroma(chroma) = selection.path {
            let pixels = reconstruct(original);
            if pixels.as_flattened() != unit.samples[component] {
                return None;
            }
            let solved = SolvedBlock {
                cost: unit.cost, distortion: unit.errors[component], block: block.clone(),
                reconstructed: pixels.map(|row| row.map(i32::from)),
            };
            let residual = std::array::from_fn(|y| std::array::from_fn(|x| source[y][x] - predicted[y][x]));
            let trial = search_chroma_residual(
                &source, &predicted, &residual, original, &solved,
                AdaptiveOptions { scaling, ..self.options }, q.scale[component], q.lambda, i64::MAX,
                wrap, chroma.solver, Some((contexts.residuals[subsample], range)),
            )?;
            let samples = trial.reconstructed.map(|row| row.map(|pixel| pixel as u8));
            let structure = luma_structure_loss(&source, &unit.samples[component], samples.as_flattened());
            let mut unit = unit.clone();
            unit.blocks[component] = trial.block;
            if !unit.coded() {
                return None;
            }
            unit.errors[component] = trial.distortion;
            unit.samples[component].copy_from_slice(samples.as_flattened());
            return Some(TransformRefitCandidate { unit: Box::new(unit), qp, structure });
        }
        let transformed = transform::forward_inter_dct(std::array::from_fn(|y| {
            std::array::from_fn(|x| source[y][x] - predicted[y][x])
        }));
        let search = crate::heic::residual::ResidualGroupSearch {
            contexts: contexts.residuals[subsample],
            range,
            luma: !chroma,
            strength: selection.rate,
            lambda: q.lambda,
        };
        let step = 64 * N as i64 * i64::from(q.scale[component]);
        let levels = match selection.path {
            InterLevelPath::Baseline => search.fit_levels(&transformed, original, step, scaling, block.scan),
            InterLevelPath::Context(passes) => search.fit_levels_with_context(
                &transformed, original, step, scaling, block.scan, passes,
            ),
            InterLevelPath::Trellis(width) => search.trellis(
                &transformed, original, step, scaling, block.scan, width,
            ),
            InterLevelPath::Live(policy) => search.live_trellis(
                &transformed, original, step, scaling, block.scan, policy,
            ),
            InterLevelPath::Chroma(_) => unreachable!(),
        }?;
        if reconstruct(original).as_flattened() != unit.samples[component] {
            return None;
        }
        let samples = reconstruct(&levels);
        let structure = luma_structure_loss(&source, &unit.samples[component], samples.as_flattened());
        if chroma {
            let bias = |pixels: &[u8]| {
                source.iter().flatten().zip(pixels)
                    .map(|(&s, &p)| i64::from(s - i32::from(p))).sum::<i64>().abs()
            };
            if bias(samples.as_flattened()) > bias(&unit.samples[component]) + (N * N) as i64 / 8 {
                return None;
            }
        }
        let error = samples.iter().flatten().zip(source.iter().flatten())
            .map(|(&p, &s)| i64::from(i32::from(p) - s).pow(2)).sum();
        let mut trial = unit.clone();
        trial.blocks[component].coefficients = levels.iter().flatten().any(|&level| level != 0)
            .then(|| wrap(CoeffBuf::new(levels)));
        trial.errors[component] = error;
        trial.samples[component].copy_from_slice(samples.as_flattened());
        Some(TransformRefitCandidate { unit: Box::new(trial), qp, structure })
    }

    pub(super) fn transform_candidates<const N: usize, const C: usize, const H: usize, const K: usize>(
        &self,
        unit: &TemporalUnit,
        xy: [usize; 2],
        q: Quantization,
        qp: u8,
        permit_qp: bool,
        refit: &TransformRefit,
        whole: fn(CoeffBuf<N>) -> Coefficients,
        color: fn(CoeffBuf<C>) -> Coefficients,
        half_y: fn(CoeffBuf<H>) -> Coefficients,
        half_c: fn(CoeffBuf<K>) -> Coefficients,
    ) -> Vec<TransformRefitCandidate> {
        if let Some(zero) = refit.zero {
            return self
                .zero_residual_candidate::<N, C>(unit, xy, qp, zero.planes, refit.policy.local_loss)
                .into_iter()
                .collect();
        }
        let motion = BudgetMotion::new(unit);
        let Some(planes) = self.budget_planes::<N, C>(xy, motion) else {
            return Vec::new();
        };
        let is_split = unit.transform.is_some();
        let mut results = Vec::new();
        let mut solve = |split, step: i8| {
            let new_qp = qp.saturating_add_signed(step).min(51);
            let scale = if step == 0 {
                q
            } else {
                Quantization {
                    lambda: q.lambda,
                    ..Quantization::new(new_qp, 8, self.options.picture)
                }
            };
            let trial = if split {
                planes.split_transform(scale, self.options, motion, half_y, half_c, None)
            } else {
                Some(planes.solve(scale, self.options, motion, whole, color))
            };
            if let Some(trial) = trial {
                let structure =
                    luma_structure_loss(&planes.y.source, &unit.samples[0], &trial.samples[0]);
                results.push(TransformRefitCandidate {
                    unit: Box::new(trial),
                    qp: new_qp,
                    structure,
                });
            }
        };
        let shapes = refit.policy.shapes;
        if shapes & 1 != 0 {
            solve(!is_split, 0);
        }
        if permit_qp {
            if shapes & 2 != 0 {
                solve(is_split, 2);
            }
            if shapes & 4 != 0 {
                solve(!is_split, 2);
            }
            if shapes & 16 != 0 {
                solve(is_split, 1);
            }
        }
        if shapes & 8 != 0
            && let Some(primary) = self.bi
            && let Some(between) =
                self.refine_exact_motion_grid::<8, false>(primary, xy, N, q, motion.between, None)
        {
            let alternate = BudgetMotion {
                past: PastMotion {
                    vector: between.vectors[0],
                    older: false,
                },
                between,
            };
            if let Some(alternate_planes) = self.budget_planes::<N, C>(xy, alternate) {
                let trial = if is_split {
                    alternate_planes.split_transform(q, self.options, alternate, half_y, half_c, None)
                } else {
                    Some(alternate_planes.solve(q, self.options, alternate, whole, color))
                };
                if let Some(trial) = trial {
                    let structure =
                        luma_structure_loss(&planes.y.source, &unit.samples[0], &trial.samples[0]);
                    results.push(TransformRefitCandidate {
                        unit: Box::new(trial),
                        qp,
                        structure,
                    });
                }
            }
        }
        results
    }

    pub(super) fn refit_inter_transforms(
        &mut self,
        tree: &mut Tree,
        origin: [usize; 2],
        qp: &mut u8,
        q: &mut Quantization,
        groups: &mut Option<QpGroups<u8>>,
        previous_qp: u8,
        contexts: &Contexts,
        range: u16,
        refit: &mut TransformRefit,
        allow_qp_change: bool,
    ) {
        let is_split = matches!(tree, Tree::Split(_));
        let places = if is_split { 4 } else { 1 };
        let side = if is_split { CTU / 2 } else { CTU };
        let permit_qp = allow_qp_change
            && (!is_split || (groups.is_some() && guarded_quantization_group().is_none()));
        let count = |picture: &Self, tree: &mut Tree, root_qp, targets| {
            if let Some(targets) = targets {
                let mut c = contexts.snapshot_inter_tree(origin, CTU);
                let mut coder = Cabac::counter(range);
                let mut prior = previous_qp;
                c.quantized_ctu(
                    &mut coder, picture, tree, origin, targets, root_qp, &mut prior, None, None,
                );
                coder.bits_q8(range)
            } else {
                let mut c = contexts.snapshot_inter_tree(origin, CTU);
                let mut coder = Cabac::counter(range);
                let mut delta = Some(i32::from(root_qp) - i32::from(previous_qp));
                c.tree(
                    &mut coder, picture, origin[0], origin[1], CTU, tree, &mut delta,
                );
                coder.bits_q8(range)
            }
        };
        // In this path a winner only changes coefficients and reconstructed pixels.
        // B-slice counting derives the predicted contexts from the CTU, not those pixels.
        let reuse = self.bidirectional && is_split && groups.is_none() && refit.zero.is_some()
            && crate::scoped_once!(bool, || crate::preset::tuning_var("R380_REUSE_ZERO_COUNT").as_deref() == Ok("1"));
        let mut current_bits = None;
        for i in 0..places {
            let address = is_split.then_some(i);
            let later_intra = match tree {
                Tree::Split(children) => children[i + 1..]
                    .iter()
                    .flatten()
                    .any(|child| contains_intra(child)),
                _ => false,
            };
            let Some(unit) = transform_refit_leaf(tree, address) else {
                continue;
            };
            if !unit.coded() {
                continue;
            }
            let xy = if is_split {
                let (dx, dy) = CHILDREN[i];
                [origin[0] + dx * side, origin[1] + dy * side]
            } else {
                origin
            };
            let unit_qp = groups.filter(|_| is_split).map_or(*qp, |groups| groups.at(xy));
            let unit_q = Quantization {
                lambda: q.lambda,
                ..Quantization::new(unit_qp, 8, self.options.picture)
            };
            let delta = Some(i32::from(unit_qp) - i32::from(previous_qp));
            let has_enough_residual = |unit: &TemporalUnit| {
                contexts.inter_residual_bits(range, side, unit, delta, self.options.transform_skip)
                    > refit.policy.minimum_bits
            };
            if refit.zero.is_none() && refit.levels.is_none() && !has_enough_residual(unit) {
                continue;
            }
            let base_errors = unit.errors;
            let base_split = unit.transform.is_some();
            let base_motion = unit.b_motion();
            let candidates = if let Some(selection) = refit.levels {
                if unit.transform.is_some() {
                    if let InterLevelPath::Chroma(policy) = selection.path {
                        if !policy.split || side < selection.minimum_side {
                            continue;
                        }
                        if is_split {
                            self.split_chroma_candidates::<8>(unit, xy, unit_q, unit_qp, policy, contexts, range)
                        } else {
                            self.split_chroma_candidates::<16>(unit, xy, unit_q, unit_qp, policy, contexts, range)
                        }
                    } else {
                        if selection.split_luma == SplitLumaMode::Off {
                            continue;
                        }
                        let candidate = if is_split {
                            self.inter_split_level_candidate::<16>(unit, xy, unit_q, unit_qp, selection, refit, contexts, range)
                        } else {
                            self.inter_split_level_candidate::<32>(unit, xy, unit_q, unit_qp, selection, refit, contexts, range)
                        };
                        candidate.into_iter().collect()
                    }
                } else {
                    if selection.split_luma == SplitLumaMode::Only {
                        continue;
                    }
                    let components: &[usize] = if selection.chroma { &[1, 2] } else { &[0] };
                    components.iter().filter_map(|&component| {
                        if let InterLevelPath::Chroma(policy) = selection.path {
                            if !policy.whole || !policy.includes(component) {
                                return None;
                            }
                        }
                        macro_rules! candidate {
                            ($values:expr, $wrap:path) => {
                                self.inter_level_candidate(
                                    unit, component, xy, unit_q, unit_qp, selection, contexts, range, $values, $wrap,
                                )
                            };
                        }
                        match unit.blocks[component].coefficients.as_ref() {
                            Some(Coefficients::N8(levels)) if selection.chroma => candidate!(levels, Coefficients::N8),
                            Some(Coefficients::N16(levels)) => candidate!(levels, Coefficients::N16),
                            Some(Coefficients::N32(levels)) => candidate!(levels, Coefficients::N32),
                            _ => None,
                        }
                    }).collect()
                }
            } else if is_split {
                self.transform_candidates(
                    unit,
                    xy,
                    unit_q,
                    unit_qp,
                    permit_qp,
                    refit,
                    Coefficients::N16,
                    Coefficients::N8,
                    Coefficients::N8,
                    Coefficients::N4,
                )
            } else {
                self.transform_candidates(
                    unit,
                    xy,
                    unit_q,
                    unit_qp,
                    permit_qp,
                    refit,
                    Coefficients::N32,
                    Coefficients::N16,
                    Coefficients::N16,
                    Coefficients::N8,
                )
            };
            if candidates.is_empty() || refit.zero.is_some() && !has_enough_residual(unit) {
                continue;
            }
            let mut baseline = current_bits;
            let mut winner = None;
            for trial in candidates {
                // Later intra CUs have already been solved against this
                // group's right and bottom samples in coding order.
                if later_intra
                    && !preserves_intra_boundary(
                        transform_refit_leaf(tree, address).unwrap(),
                        &trial.unit,
                        side,
                    )
                {
                    if refit.trace {
                        eprintln!(
                            "R149_INTRA_BOUNDARY\t{}\t{}\t{}\t{side}",
                            refit.poc, xy[0], xy[1]
                        );
                    }
                    continue;
                }
                let loss = std::array::from_fn(|c| trial.unit.errors[c] - base_errors[c]);
                let quality = refit.permits(xy, side, loss, trial.structure);
                if !quality && !refit.trace {
                    continue;
                }
                #[cfg(r380_count_audit)]
                if let Some(cached) = current_bits {
                    assert_eq!(cached, count(self, tree, *qp, *groups));
                    eprintln!("R380_COUNT_HIT\t{}\t{}\t{}", refit.poc, xy[0], xy[1]);
                }
                let initial = *baseline.get_or_insert_with(|| count(self, tree, *qp, *groups));
                let trial_qp = trial.qp;
                let mut targets = *groups;
                let mut root_qp = *qp;
                if address.is_some() {
                    if let Some(targets) = &mut targets {
                        targets.set(xy, trial.qp);
                    }
                } else {
                    root_qp = trial.qp;
                }
                let structure = trial.structure;
                let unit = transform_refit_leaf(tree, address).unwrap();
                let original = std::mem::replace(unit, trial.unit);
                let proposed = count(self, tree, root_qp, targets);
                let trial =
                    std::mem::replace(transform_refit_leaf(tree, address).unwrap(), original);
                let saved = initial - proposed;
                let rate = refit.zero.map(|policy| policy.rate)
                    .or_else(|| refit.levels.map(|policy| policy.rate)).unwrap_or(100);
                let value = saved * unit_q.lambda * rate / 100 - 256 * (2 * loss[0] + loss[1] + loss[2]);
                let eligible = quality && saved >= 256 * refit.policy.minimum_bits && value > 0;
                if refit.trace {
                    eprintln!(
                        "{}\t{}\t{}\t{}\t{side}\t{unit_qp}\t{}\t{}\t{}\t{initial}\t{saved}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        if refit.zero.is_some() { "R157_ZERO" }
                        else if refit.levels.is_some_and(|levels| matches!(levels.path, InterLevelPath::Chroma(_))) { "R236_LATE_CHROMA" }
                        else if refit.levels.is_some_and(|levels| matches!(levels.path, InterLevelPath::Live(_))) { "R233_LATE_LEVEL" }
                        else if refit.levels.is_some_and(|levels| levels.chroma) { "R183_CHROMA_LEVEL" }
                        else if refit.levels.is_some() { "R171_LEVEL" }
                        else { "R149_TU" },
                        refit.poc,
                        xy[0],
                        xy[1],
                        u8::from(base_split),
                        u8::from(trial.transform.is_some()),
                        trial_qp,
                        loss[0],
                        loss[1],
                        loss[2],
                        structure[0],
                        structure[1],
                        u8::from(eligible),
                        u8::from(trial.b_motion() != base_motion)
                    );
                }
                if eligible
                    && winner
                        .as_ref()
                        .is_none_or(|&(_, _, _, _, _, best)| value > best)
                {
                    winner = Some((trial, root_qp, targets, loss, proposed, value));
                }
            }
            current_bits = if reuse { baseline } else { None };
            if let Some((unit, root_qp, targets, loss, proposed, _)) = winner.filter(|_| !refit.shadow) {
                current_bits = (reuse && root_qp == *qp && targets == *groups
                    && unit.b_motion() == base_motion).then_some(proposed);
                for c in 0..3 {
                    refit.used[c] += loss[c];
                }
                self.write_inter_neighbours(xy, side, Some(&unit));
                if unit.b_motion() != base_motion && !self.b_spatial.is_empty() {
                    for row in (xy[1]..xy[1] + side).step_by(MIN_CU) {
                        let start = self.index(xy[0], row);
                        self.b_spatial[start..start + side / MIN_CU].fill(Some(unit.b_motion()));
                    }
                }
                *transform_refit_leaf(tree, address).unwrap() = unit;
                if root_qp != *qp {
                    *q = Quantization {
                        lambda: q.lambda,
                        ..Quantization::new(root_qp, 8, self.options.picture)
                    };
                    *qp = root_qp;
                }
                *groups = targets;
            }
        }
    }
}
