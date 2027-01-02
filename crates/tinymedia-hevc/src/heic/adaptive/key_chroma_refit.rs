use super::*;

pub(super) const KEY_CHROMA_SIDE: usize = CTU / 2;

#[derive(Clone, Copy)]
pub(super) struct KeyChromaRefit {
    pub(super) minimum_rate: i64,
    pub(super) block_loss: i64,
    pub(super) frame_loss: i64,
    pub(super) bias: i64,
    pub(super) movement_price: i64,
    pub(super) maximum_movement: i64,
    pub(super) fixed_edge: usize,
    pub(super) filter_size: bool,
    pub(super) regions: Option<&'static [(usize, usize, u8)]>,
    pub(super) residual: IntraResidualPolicy,
    pub(super) used: [i64; 2],
    pub(super) trace: bool,
}

impl KeyChromaRefit {
    pub(super) fn configured() -> Option<Self> {
        crate::scoped_once!(Option<KeyChromaRefit>, || {
            let setting = crate::preset::tuning_var("R288_KEY_CHROMA_REFIT").ok()?;
            let (limits, residual) = setting.split_once(';')?;
            let mut fields = limits.split(',');
            let mut number = |low, high| fields.next()?.parse::<i64>().ok().map(|n| n.clamp(low, high));
            let residual = IntraResidualPolicy::read(&mut residual.split(','))?;
            (residual.planes & 6 != 0).then_some(Self {
                minimum_rate: number(1, 1000)?,
                block_loss: number(0, 1500)?,
                frame_loss: number(0, 300)?,
                bias: number(0, 800)?,
                movement_price: number(0, 350)?,
                maximum_movement: number(1, 64_000)?,
                fixed_edge: crate::preset::tuning_var("R288_KEY_CHROMA_EDGE").ok()
                    .and_then(|value| value.parse::<usize>().ok()).unwrap_or(0).min(4),
                filter_size: crate::preset::tuning_var_os("R288_KEY_CHROMA_SIZE_FILTER").is_some(),
                regions: key_chroma_regions(),
                residual,
                used: [0; 2],
                trace: crate::preset::tuning_var_os("R288_KEY_CHROMA_TRACE").is_some(),
            })
        })
    }
}

pub(super) fn key_chroma_regions() -> Option<&'static [(usize, usize, u8)]> {
    static REGIONS: OnceLock<Option<Vec<(usize, usize, u8)>>> = OnceLock::new();
    REGIONS.get_or_init(|| {
        let source = crate::preset::tuning_var_os("R288_KEY_CHROMA_MAP")?;
        let raw = std::fs::read_to_string(source).expect("key chroma region map");
        let mut regions = raw.lines().map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let x = fields.next().unwrap().parse::<usize>().unwrap();
            let y = fields.next().unwrap().parse::<usize>().unwrap();
            let mask = fields.next().unwrap().parse::<u8>().unwrap();
            assert!(fields.next().is_none() && x % CTU == 0 && y % CTU == 0 && matches!(mask, 2 | 4 | 6));
            (y, x, mask)
        }).collect::<Vec<_>>();
        regions.sort_unstable();
        assert!(regions.windows(2).all(|pair| (pair[0].0, pair[0].1) != (pair[1].0, pair[1].1)));
        Some(regions)
    }).as_deref()
}

pub(super) fn key_chroma_level_rate(tree: &Tree, component: usize, minimum_side: usize) -> i64 {
    pub(super) fn rate(block: &Option<Block>, minimum_side: usize) -> i64 {
        match block.as_ref().and_then(|b| b.coefficients.as_ref()) {
            Some(Coefficients::N4(levels)) if minimum_side <= 4 => approximate_coefficient_bits(levels),
            Some(Coefficients::N8(levels)) if minimum_side <= 8 => approximate_coefficient_bits(levels),
            Some(Coefficients::N16(levels)) if minimum_side <= 16 => approximate_coefficient_bits(levels),
            Some(Coefficients::N32(levels)) if minimum_side <= 32 => approximate_coefficient_bits(levels),
            _ => 0,
        }
    }
    pub(super) fn transform(tree: &TransformTree, component: usize, minimum_side: usize) -> i64 {
        match tree {
            TransformTree::Leaf(blocks) => rate(&blocks[component], minimum_side),
            TransformTree::Split { children, chroma } => {
                rate(&chroma[component - 1], minimum_side)
                    + children.iter().map(|child| transform(child, component, minimum_side)).sum::<i64>()
            }
        }
    }
    match tree {
        Tree::Leaf(unit) => transform(&unit.transform, component, minimum_side),
        Tree::Split(children) => children.iter().flatten().map(|child| key_chroma_level_rate(child, component, minimum_side)).sum(),
        _ => 0,
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn refit_key_chroma(
        &mut self, tree: &mut Tree, origin @ [x, y]: [usize; 2], q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, fit: &mut KeyChromaRefit, poc: u8,
    ) {
        if x + CTU > self.planes[0].width || y + CTU > self.planes[0].height { return; }
        let mask = fit.regions.map_or(fit.residual.planes, |regions| {
            regions.binary_search_by_key(&(y, x), |&(y, x, _)| (y, x)).ok()
                .map_or(0, |i| regions[i].2 & fit.residual.planes)
        });
        if mask == 0 { return; }
        let center @ [cx, cy] = [x / 2, y / 2];
        let progress = (cy * self.planes[1].width + (cx + KEY_CHROMA_SIDE) * KEY_CHROMA_SIDE) as i64;
        let area = (KEY_CHROMA_SIDE * KEY_CHROMA_SIDE) as i64;
        let saved_residual = self.options.intra_residual;
        let minimum_side = if fit.filter_size { fit.residual.minimum_side } else { 4 };
        let count = |picture: &Self, tree: &mut Tree| {
            contexts.count_inter_tree(range, picture, origin, CTU, tree, delta)
        };
        for component in 1..=2 {
            if mask & (1 << component) == 0 || key_chroma_level_rate(tree, component, minimum_side) < fit.minimum_rate {
                continue;
            }
            let plane = &mut self.planes[component];
            let mut samples = [[0; KEY_CHROMA_SIDE]; KEY_CHROMA_SIDE];
            for (dy, row) in samples.iter_mut().enumerate() {
                let start = (cy + dy) * plane.stride + cx;
                let pixels = &mut plane.reconstructed[start..start + KEY_CHROMA_SIDE];
                row.copy_from_slice(pixels);
                pixels.fill(-1);
            }

            let mut changed = tree.clone();
            self.options.intra_residual = Some(fit.residual);
            let valid = self.rebuild_key_chroma(&mut changed, origin, CTU, component, q, delta.is_some());
            self.options.intra_residual = saved_residual;
            let plane = &self.planes[component];
            let border = KEY_CHROMA_SIDE - fit.fixed_edge;
            let preserves_edge = fit.fixed_edge == 0 || samples.iter().enumerate().all(|(dy, row)| {
                let start = (cy + dy) * plane.stride + cx;
                let first = if dy >= border { 0 } else { border };
                plane.reconstructed[start + first..start + KEY_CHROMA_SIDE] == row[first..]
            });
            let metrics = (valid && preserves_edge).then(|| measure_chroma_patch(
                plane, center, KEY_CHROMA_SIDE, samples.as_flattened(), fit.bias,
            )).flatten();
            let bounded = metrics.filter(|&(loss, movement)| {
                loss * 1000 <= area * fit.block_loss
                    && (fit.used[component - 1] + loss) * 1000 <= progress * fit.frame_loss
                    && movement * 1000 <= area * fit.maximum_movement
            });
            if let Some((loss, movement)) = bounded {
                let saved = count(self, tree) - count(self, &mut changed);
                if saved >= 2 && loss * 100 + fit.movement_price * movement < saved * q.lambda * 100 {
                    *tree = changed;
                    fit.used[component - 1] += loss;
                    if fit.trace {
                        eprintln!("R288_KEY_CHROMA\t{poc}\t{x}\t{y}\t{component}\t{saved}\t{loss}\t{movement}");
                    }
                    continue;
                }
            }
            let plane = &mut self.planes[component];
            for (dy, row) in samples.iter().enumerate() {
                let start = (cy + dy) * plane.stride + cx;
                plane.reconstructed[start..start + KEY_CHROMA_SIDE].copy_from_slice(row);
            }
        }
    }

    pub(super) fn rebuild_key_chroma(
        &mut self, tree: &mut Tree, xy @ [x, y]: [usize; 2], side: usize,
        component: usize, q: Quantization, lock_delta: bool,
    ) -> bool {
        match tree {
            Tree::Leaf(unit) => {
                let mode = chroma_mode(unit.luma.first(), unit.explicit_chroma);
                let coded = |tree: &TransformTree| (0..3).any(|c| tree.coded(c));
                let had_delta = lock_delta && coded(&unit.transform);
                unit.errors[component] = self.rebuild_key_chroma_transform(&mut unit.transform, xy, side, component, q, mode);
                !lock_delta || had_delta == coded(&unit.transform)
            }
            Tree::Split(children) => {
                let half = side / 2;
                CHILDREN.into_iter().zip(children.iter_mut()).all(|((dx, dy), child)| {
                    child.as_deref_mut().is_none_or(|child| self.rebuild_key_chroma(
                        child, [x + dx * half, y + dy * half], half, component, q, lock_delta,
                    ))
                })
            }
            _ => false,
        }
    }

    pub(super) fn rebuild_key_chroma_transform(
        &mut self, tree: &mut TransformTree, [x, y]: [usize; 2], side: usize,
        component: usize, q: Quantization, mode: u8,
    ) -> i64 {
        let entry = match tree {
            TransformTree::Leaf(blocks) => &mut blocks[component],
            TransformTree::Split { children, chroma } => {
                let half = side / 2;
                if chroma[component - 1].is_none() {
                    return CHILDREN.into_iter().zip(children.iter_mut()).map(|((dx, dy), child)| {
                        self.rebuild_key_chroma_transform(child, [x + dx * half, y + dy * half], half, component, q, mode)
                    }).sum();
                }
                &mut chroma[component - 1]
            }
        };
        if entry.is_none() { return 0; }
        let (_, distortion, block) = self.block(component, x / 2, y / 2, side / 2, mode, q, None);
        *entry = Some(block);
        distortion
    }
}
