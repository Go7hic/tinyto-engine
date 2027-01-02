use super::*;

#[derive(Clone, Copy)]
pub(super) enum ParentDirections {
    Sampled,
    Hardware(&'static std::collections::HashMap<[u16; 3], [u8; 2]>),
}

#[derive(Clone, Copy)]
pub(super) struct ParentModeSearch {
    pub(super) directions: ParentDirections,
    pub(super) modes: usize,
    pub(super) quantizer_trials: u8,
    pub(super) luma_mse_milli: i64,
    pub(super) chroma_mse_milli: i64,
    pub(super) tile_ssim_millionths: i64,
    pub(super) rate_percent: i64,
    pub(super) split_transform: bool,
    pub(super) commit: bool,
    pub(super) trace: bool,
}

impl ParentModeSearch {
    pub(super) fn for_role(role: u8) -> Option<Self> {
        let (roles, policy) = (crate::scoped_once!(Option<(u8, ParentModeSearch)>, || {
            let value = crate::preset::tuning_var("R371_PARENT_MODES").ok()?;
            let mut fields = value.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let source = fields.next()?;
            let directions = match source {
                "sampled" => ParentDirections::Sampled,
                "hardware" => ParentDirections::Hardware(read_hardware_parents()?),
                _ => return None,
            };
            let modes = fields.next()?.parse::<usize>().ok()?.clamp(1, 4);
            let quantizer_trials = fields.next()?.parse::<u8>().ok()?.min(2);
            let mut number = |max| fields.next()?.parse::<i64>().ok().filter(|value| (0..=max).contains(value));
            let luma_mse_milli = number(3000)?;
            let chroma_mse_milli = number(3000)?;
            let tile_ssim_millionths = number(9000)?;
            let rate_percent = number(800)?;
            let split_transform = if matches!(directions, ParentDirections::Hardware(_)) {
                false
            } else {
                crate::preset::tuning_var_os("R371_PARENT_SPLIT").is_some()
            };
            Some((roles, Self {
                directions, modes, quantizer_trials, luma_mse_milli, chroma_mse_milli,
                tile_ssim_millionths, rate_percent, split_transform,
                commit: crate::preset::tuning_var_os("R371_PARENT_SHADOW").is_none(),
                trace: crate::preset::tuning_var_os("R371_PARENT_TRACE").is_some(),
            }))
        }))?;
        (roles & role != 0).then_some(policy)
    }
}

pub(super) fn read_hardware_parents() -> Option<&'static std::collections::HashMap<[u16; 3], [u8; 2]>> {
    static MAP: OnceLock<std::collections::HashMap<[u16; 3], [u8; 2]>> = OnceLock::new();
    let path = crate::preset::tuning_var_os("R371_PARENT_MAP")?;
    Some(MAP.get_or_init(|| {
        let stream = std::fs::read_to_string(path).expect("read diagnostic intra direction map");
        let mut map = std::collections::HashMap::new();
        for line in stream.lines() {
            let mut words = line.split_ascii_whitespace();
            let [poc, x, y, luma, chroma] = std::array::from_fn(|_| {
                words.next().expect("diagnostic intra direction column").parse::<u16>().unwrap()
            });
            assert!(words.next().is_none() && poc <= 255 && luma <= 34 && chroma <= 4);
            assert!(map.insert([poc, x, y], [luma as u8, chroma as u8]).is_none());
        }
        map
    }))
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn sampled_parent_modes(
        &self, xy @ [x, y]: [usize; 2], source: &[[i32; CTU]; CTU], predicted: [u8; 3],
    ) -> [(i64, u8); 35] {
        let refs = self.planes[0].references(x, y, CTU, self.depth);
        let mut rank = std::array::from_fn(|mode| {
            let mode = mode as u8;
            let prediction = refs.prediction(mode, true, self.depth);
            let mut cost = if predicted.contains(&mode) { 0 } else { 32 };
            for (dx, dy) in CHILDREN {
                let residual = std::array::from_fn(|row| std::array::from_fn(|col| {
                    let px = 16 * dx + 4 * col + 1;
                    let py = 16 * dy + 4 * row + 1;
                    source[py][px] - prediction.sample(px, py)
                }));
                cost += transform::hadamard_cost(residual);
            }
            (cost, mode)
        });
        rank.sort_unstable();
        rank
    }

    pub(super) fn test_parent_modes(
        &mut self, tree: &mut Tree, xy @ [x,y]: [usize; 2], local_qp: u8, q: Quantization,
        contexts: &Contexts, range: u16, delta: Option<i32>, policy: ParentModeSearch, poc: u8,
    ) -> Option<(u8, Quantization)> {
        let Tree::Split(children) = tree else { return None; };
        if x + CTU > self.planes[0].width || y + CTU > self.planes[0].height {
            return None;
        }
        let mapped = if let ParentDirections::Hardware(map) = policy.directions {
            Some(*map.get(&[u16::from(poc), u16::try_from(x).ok()?, u16::try_from(y).ok()?])?)
        } else { None };
        let mut errors = [0i64; 3];
        let mut child_modes = [0u8; 4];
        for (i, child) in children.iter().enumerate() {
            let Some(Tree::Leaf(unit)) = child.as_deref() else { return None; };
            let LumaModes::Whole(mode) = unit.luma else { return None; };
            child_modes[i] = mode.value;
            for (dst, value) in errors.iter_mut().zip(unit.errors) {
                *dst += value;
            }
        }

        let predicted = self.key_shape_modes(x, y);
        let source = self.planes[0].source_block::<CTU>(x, y);
        let choices: Vec<_> = if let Some([luma, chroma]) = mapped {
            vec![(luma, (chroma < 4).then_some(chroma))]
        } else {
            self.sampled_parent_modes(xy, &source, predicted).into_iter().take(policy.modes)
                .map(|(_, mode)| (mode, self.choose_chroma_mode(x / 2, y / 2, CTU / 2, mode)))
                .collect()
        };
        let count = |picture: &Self, tree: &mut Tree, step: i8| {
            contexts.count_inter_tree(range, picture, xy, CTU, tree, delta.map(|base| base + i32::from(step)))
        };
        let before = count(self, tree, 0);
        let area = (CTU * CTU) as i64;
        let allowance = [area * policy.luma_mse_milli / 1000, area * policy.chroma_mse_milli / 4000,
                         area * policy.chroma_mse_milli / 4000];
        let maximum_errors = std::array::from_fn(|i| errors[i] + allowance[i]);
        let steps = if delta.is_none() { 0 } else { policy.quantizer_trials };
        let mut original = std::array::from_fn(|_| Vec::new());
        let mut saved = std::array::from_fn(|_| Vec::new());
        self.save(x, y, CTU, &mut original);
        let old_pixels = std::array::from_fn::<_, {CTU * CTU}, _>(|i| original[0][i] as u8);
        let mut best_score = 0;
        let mut best = None;

        for (mode, chroma) in choices {
            let luma = IntraMode { value: mode, predicted };
            let modes = [mode, chroma_mode(mode, chroma)];
            for step in [0i8, 1, -1].into_iter().take(1 + usize::from(steps)) {
                let qp = local_qp.saturating_add_signed(step).min(51);
                if step != 0 && qp == local_qp {
                    continue;
                }
                let quant = if step == 0 { q } else {
                    Quantization { lambda: q.lambda, ..Quantization::new(qp, 8, self.options.picture) }
                };
                for split in [false, true].into_iter().take(1 + usize::from(policy.split_transform)) {
                    self.clear(x, y, CTU);
                    let trial = if split {
                        let Some(trial) = self.split_transform(xy, CTU, modes, quant, 0, i64::MAX, Some(maximum_errors))
                            else { continue; };
                        trial
                    } else {
                        self.transform(x, y, CTU, modes, quant, [true; 3], None)
                    };
                    if !(0..3).any(|c| trial.tree.coded(c)) {
                        continue;
                    }
                    let loss: [i64; 3] = std::array::from_fn(|i| trial.errors[i] - errors[i]);
                    let allowed = loss.into_iter().zip(allowance).all(|(value, max)| value <= max);
                    if !allowed && !policy.trace {
                        continue;
                    }
                    let mut alternative = Tree::Leaf(Box::new(CodingUnit {
                        luma: LumaModes::Whole(luma), explicit_chroma: chroma, errors: trial.errors,
                        transform: trial.tree,
                        cost: trial.cost + quant.lambda * (luma.bits() + 2 * i64::from(chroma.is_some())),
                    }));
                    let saving = before - count(self, &mut alternative, step);
                    let [y_loss, cb_loss, cr_loss] = loss;
                    let score = saving * q.lambda * policy.rate_percent - 100 * (2 * y_loss + cb_loss + cr_loss);
                    if !policy.trace && (saving < 2 || score <= best_score) {
                        continue;
                    }
                    let plane = &self.planes[0];
                    let pixels = std::array::from_fn::<_, {CTU * CTU}, _>(|i| {
                        plane.reconstructed[(y + i / CTU) * plane.stride + x + i % CTU] as u8
                    });
                    let [ssim_sum, worst] = luma_structure_loss(&source, &old_pixels, &pixels);
                    let quality = allowed && worst <= policy.tile_ssim_millionths;
                    let valid = quality && saving >= 2 && score > 0;
                    if policy.trace {
                        let votes = child_modes.iter().filter(|&&child| child == mode).count();
                        eprintln!("R371_PARENT\t{poc}\t{x}\t{y}\t{mode}\t{local_qp}\t{step}\t{}\t{votes}\t{before}\t{saving}\t{y_loss}\t{cb_loss}\t{cr_loss}\t{ssim_sum}\t{worst}\t{}\t{}",
                            u8::from(split), u8::from(quality), u8::from(valid));
                    }
                    if valid && policy.commit && score > best_score {
                        self.save(x, y, CTU, &mut saved);
                        best_score = score;
                        best = Some((alternative, mode, qp, quant));
                    }
                }
            }
        }
        if let Some((alternative, mode, qp, quant)) = best {
            self.restore(x, y, CTU, &saved);
            self.mark(x, y, CTU, [mode; 4], 0);
            *tree = alternative;
            Some((qp, quant))
        } else {
            self.restore(x, y, CTU, &original);
            None
        }
    }
}
