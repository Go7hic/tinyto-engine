use super::*;

pub(super) fn key_quantization_map([width, height]: [usize; 2]) -> Option<Vec<i8>> {
    let path = crate::preset::tuning_var_os("R220_KEY_CTU_MAP")?;
    let columns = width.div_ceil(CTU);
    let mut offsets = vec![0; columns * height.div_ceil(CTU)];
    let data = std::fs::read_to_string(path).expect("keyframe CTU map");
    for line in data.lines() {
        let mut fields = line.split_ascii_whitespace();
        let x = fields.next().unwrap().parse::<usize>().unwrap();
        let y = fields.next().unwrap().parse::<usize>().unwrap();
        let offset = fields.next().unwrap().parse::<i8>().unwrap();
        assert!(fields.next().is_none() && x < width && y < height && x % CTU == 0 && y % CTU == 0);
        assert!((-3..=3).contains(&offset) && offset != 0);
        let cell = &mut offsets[y / CTU * columns + x / CTU];
        assert_eq!(*cell, 0);
        *cell = offset;
    }
    Some(offsets)
}

#[derive(Clone, Copy)]
pub(super) struct KeyLayout {
    pub(super) keep_large: bool,
    pub(super) small_cu_price: i64,
}

impl KeyLayout {
    pub(super) fn read() -> Option<Self> {
        let raw = crate::preset::tuning_var("R219_KEY_LAYOUT").ok()?;
        let (keep_large, price) = raw.split_once(',').expect("key layout policy");
        assert!(matches!(keep_large, "0" | "1"));
        Some(Self { keep_large: keep_large == "1", small_cu_price: price.parse::<i64>().unwrap().clamp(0, 32) })
    }
}

#[derive(Clone, Copy)]
pub(super) struct KeyShapeLeaf {
    pub(super) side: usize,
    pub(super) split_transform: bool,
    pub(super) split_prediction: bool,
    pub(super) luma: [u8; 4],
    pub(super) chroma: Option<u8>,
}

pub(super) struct KeyShape {
    pub(super) dimensions: [usize; 2],
    pub(super) columns: usize,
    pub(super) leaves: Vec<Option<KeyShapeLeaf>>,
    pub(super) lock_prediction: bool,
    pub(super) guard: Option<(i64, i64)>,
    pub(super) trace: bool,
}

#[derive(Clone, Copy)]
pub(super) struct KeyRootFit {
    pub(super) rate_weight: i64,
    pub(super) loss_milli: i64,
    pub(super) minimum_bits: i64,
    pub(super) lowpass_percent: i64,
}

impl KeyRootFit {
    pub(super) fn read() -> Option<Self> {
        crate::scoped_once!(Option<KeyRootFit>, || {
            let raw = crate::preset::tuning_var("R242_KEY_ROOT").ok()?;
            let mut fields = raw.split(',');
            let mut number = |min, max| fields.next()?.parse::<i64>().ok().map(|v| v.clamp(min, max));
            Some(Self {
                rate_weight: number(100, 250)?,
                loss_milli: number(0, 2000)?,
                minimum_bits: number(2, 256)?,
                lowpass_percent: number(100, 150)?,
            })
        })
    }
}

pub(super) enum KeyGeometry<'a> {
    Replay(&'a KeyShape),
    Whole(KeyRootFit),
}

impl KeyShape {
    pub(super) fn read(dimensions: [usize; 2]) -> Option<Self> {
        let path = crate::preset::tuning_var_os("R219_KEY_MAP")?;
        let config = crate::preset::tuning_var("R219_KEY_POLICY").expect("key shape policy");
        let mut options = config.split(',');
        let lock_prediction = match options.next().unwrap() {
            "locked" => true,
            "cu" => false,
            _ => panic!("unknown key shape policy"),
        };
        let guard = options.next().map(|loss| {
            let loss = loss.parse::<i64>().unwrap();
            let minimum_bits = options.next().unwrap().parse::<i64>().unwrap();
            assert!((0..=1000).contains(&loss) && minimum_bits >= 1);
            (loss, minimum_bits)
        });
        assert!(options.next().is_none());
        let input = std::fs::read_to_string(path).expect("key shape map");
        let mut rows = input.lines();
        let header = rows.next().unwrap().split_ascii_whitespace()
            .map(|part| part.parse::<usize>().unwrap()).collect::<Vec<_>>();
        assert_eq!(header, dimensions);
        let columns = dimensions[0].div_ceil(MIN_CU);
        let mut leaves = vec![None; columns * dimensions[1].div_ceil(MIN_CU)];
        for row in rows {
            let data = row.split_ascii_whitespace().map(|p| p.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            let [x, y, side, transform, parts, a, b, c, d, chroma] = data.try_into().unwrap();
            assert!(matches!(side, 8 | 16 | 32) && x % side == 0 && y % side == 0);
            assert!(x < dimensions[0] && y < dimensions[1] && transform <= 1 && parts <= 1);
            assert!(parts == 0 || (side == MIN_CU && transform == 1));
            assert!([a, b, c, d].into_iter().all(|m| m <= 34) && chroma <= 4);
            let index = y / MIN_CU * columns + x / MIN_CU;
            assert!(leaves[index].replace(KeyShapeLeaf {
                side, split_transform: transform != 0, split_prediction: parts != 0,
                luma: [a as u8, b as u8, c as u8, d as u8],
                chroma: (chroma < 4).then_some(chroma as u8),
            }).is_none());
        }
        Some(Self {
            dimensions, columns, leaves, lock_prediction, guard,
            trace: crate::preset::tuning_var_os("R219_KEY_TRACE").is_some(),
        })
    }

    pub(super) fn leaf_at(&self, x: usize, y: usize) -> KeyShapeLeaf {
        self.leaves[y / MIN_CU * self.columns + x / MIN_CU].expect("key shape covers the picture")
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn key_shape_modes(&self, x: usize, y: usize) -> [u8; 3] {
        let left = if x == 0 { 1 } else { self.intra_mode_at(x - 1, y) };
        let top = if y % self.coding_side == 0 { 1 } else { self.intra_mode_at(x, y - 1) };
        most_probable(left, top)
    }

    pub(super) fn replay_key_shape(&mut self, [x, y]: [usize; 2], side: usize, q: Quantization,
                        shape: &KeyShape) -> Tree {
        let leaf = shape.leaf_at(x, y);
        if leaf.side != side {
            assert!(leaf.side < side);
            let half = side / 2;
            return Tree::Split(CHILDREN.map(|(dx, dy)| {
                let (x, y) = (x + dx * half, y + dy * half);
                (x < shape.dimensions[0] && y < shape.dimensions[1])
                    .then(|| Box::new(self.replay_key_shape([x, y], half, q, shape)))
            }));
        }
        let mpm = self.key_shape_modes(x, y);
        let unit = if shape.lock_prediction {
            self.replay_key_unit([x, y], q, mpm, leaf)
        } else {
            self.unit(x, y, side, mpm, q)
        };
        self.mark(x, y, side, unit.luma.corners(), (CTU / side).ilog2() as u8);
        Tree::Leaf(Box::new(unit))
    }

    pub(super) fn replay_key_unit(&mut self, [x, y]: [usize; 2], q: Quantization, mpm: [u8; 3],
                       leaf: KeyShapeLeaf) -> CodingUnit {
        let side = leaf.side;
        let first = leaf.luma[0];
        let chroma = chroma_mode(first, leaf.chroma);
        if !leaf.split_prediction {
            let modes = [first, chroma];
            let trial = if leaf.split_transform {
                self.split_transform([x, y], side, modes, q, q.lambda * 4, i64::MAX, None).unwrap()
            } else {
                self.transform(x, y, side, modes, q, [true; 3], None)
            };
            return CodingUnit {
                luma: LumaModes::Whole(IntraMode { value: first, predicted: mpm }),
                explicit_chroma: leaf.chroma, transform: trial.tree,
                cost: trial.cost, errors: trial.errors,
            };
        }
        let mut modes = [IntraMode { value: 1, predicted: mpm }; 4];
        let mut errors = [0; 3];
        let mut cost = q.lambda * 3;
        let children = CHILDREN.map(|(dx, dy)| {
            let index = dy * 2 + dx;
            let (px, py) = (x + 4 * dx, y + 4 * dy);
            let left = if dx != 0 { modes[index - 1].value }
                else if px != 0 { self.intra_mode_at(px - 1, py) } else { 1 };
            let top = if dy != 0 { modes[index - 2].value }
                else if py % self.coding_side != 0 { self.intra_mode_at(px, py - 1) } else { 1 };
            let mode = IntraMode { value: leaf.luma[index], predicted: most_probable(left, top) };
            modes[index] = mode;
            let (price, error, block) = self.block(0, px, py, 4, mode.value, q, None);
            cost += price + q.lambda * mode.bits();
            errors[0] += error;
            TransformTree::Leaf([Some(block), None, None])
        });
        let chroma = [1, 2].map(|component| {
            let (price, error, block) = self.block(component, x / 2, y / 2, 4, chroma, q, None);
            cost += price;
            errors[component] += error;
            Some(block)
        });
        CodingUnit {
            luma: LumaModes::Parts(modes), explicit_chroma: leaf.chroma,
            transform: TransformTree::Split { children: Box::new(children), chroma }, cost, errors,
        }
    }

    pub(super) fn choose_key_shape(&mut self, [x, y]: [usize; 2], q: Quantization, geometry: KeyGeometry<'_>,
                        context: &Contexts, range: u16, delta: Option<i32>) -> Tree {
        let (loss, minimum_bits, trace) = match &geometry {
            KeyGeometry::Replay(shape) => {
                let Some((loss, minimum_bits)) = shape.guard else {
                    return self.replay_key_shape([x, y], CTU, q, shape);
                };
                (loss, minimum_bits, shape.trace)
            }
            KeyGeometry::Whole(policy) => (policy.loss_milli, policy.minimum_bits,
                crate::preset::tuning_var_os("R242_KEY_ROOT_TRACE").is_some()),
        };
        let mut original = self.tree(x, y, CTU, q, None);
        if x + CTU > self.planes[0].stride || y + CTU > self.planes[0].rows {
            return original;
        }
        if matches!(geometry, KeyGeometry::Whole(_)) && !matches!(original, Tree::Split(_)) {
            return original;
        }
        let bits = context.count_inter_tree(range, self, [x, y], CTU, &mut original, delta);
        let original_errors = partition_errors(&original);
        let mut pixels = std::array::from_fn(|_| Vec::new());
        self.save(x, y, CTU, &mut pixels);
        let mut marks = [([0; 4], 0); CU_PER_CTU * CU_PER_CTU];
        for (i, (mode, depth)) in marks.iter_mut().enumerate() {
            let slot = self.index(x + i % CU_PER_CTU * MIN_CU, y + i / CU_PER_CTU * MIN_CU);
            *mode = self.modes[slot];
            *depth = self.depths[slot];
        }
        self.clear(x, y, CTU);
        let (mut trial, lowpass_ok) = match geometry {
            KeyGeometry::Replay(shape) => (self.replay_key_shape([x, y], CTU, q, shape), true),
            KeyGeometry::Whole(policy) => {
                let weighted = Quantization { lambda: (q.lambda * policy.rate_weight / 100).max(1), ..q };
                let unit = self.unit(x, y, CTU, self.key_shape_modes(x, y), weighted);
                self.mark(x, y, CTU, unit.luma.corners(), 0);
                let lowpass_ok = self.anchor_dc_guard([x,y], &pixels[0], policy.lowpass_percent, 4);
                (Tree::Leaf(Box::new(unit)), lowpass_ok)
            }
        };
        let trial_errors = partition_errors(&trial);
        let trial_bits = context.count_inter_tree(range, self, [x, y], CTU, &mut trial, delta);
        let allowable = |i| loss * ((CTU * CTU) >> (2 * usize::from(i != 0))) as i64 / 1000;
        let within_loss = (0..3).all(|i| trial_errors[i] - original_errors[i] <= allowable(i));
        let take = trial_bits + minimum_bits <= bits && within_loss && lowpass_ok;
        if trace {
            eprintln!("R219_KEY\t{x}\t{y}\t{bits}\t{trial_bits}\t{:?}\t{:?}\t{}",
                original_errors, trial_errors, u8::from(take));
        }
        if take {
            return trial;
        }
        self.restore(x, y, CTU, &pixels);
        for (i, (mode, depth)) in marks.into_iter().enumerate() {
            let slot = self.index(x + i % CU_PER_CTU * MIN_CU, y + i / CU_PER_CTU * MIN_CU);
            self.modes[slot] = mode;
            self.depths[slot] = depth;
        }
        original
    }
}
