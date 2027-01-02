use super::*;

#[derive(Clone, Copy)]
pub(super) struct BGradientMotion {
    pub(super) replace: bool,
    pub(super) inside_shortlist: bool,
    pub(super) roles: u8,
    pub(super) minimum_side: usize,
    pub(super) radius: i16,
    pub(super) grid: usize,
    pub(super) signal_weight: i64,
    pub(super) luma_limit: i64,
}

impl BGradientMotion {
    pub(super) fn get(role: u8) -> Option<Self> {
        (&crate::scoped_once!(Option<BGradientMotion>, || {
                let raw = crate::preset::tuning_var("R152_GRADIENT_MOTION").ok()?;
                let mut fields = raw.split(',');
                let stage = fields.next()?;
                let inside_shortlist = stage == "rank";
                let replace = inside_shortlist || stage == "replace";
                let roles = fields.next()?.parse::<u8>().ok()?;
                let minimum_side = fields.next()?.parse::<usize>().ok()?.clamp(8, 32);
                let radius = fields.next()?.parse::<i16>().ok()?.clamp(1, 16);
                let grid = if fields.next()? == "8" { 8 } else { 4 };
                let signal_weight = fields.next()?.parse::<i64>().ok()?.clamp(0, 400);
                let luma_limit = fields
                    .next()
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(130)
                    .clamp(85, 150);
                Some(Self {
                    replace,
                    inside_shortlist,
                    roles,
                    minimum_side,
                    radius,
                    grid,
                    signal_weight,
                    luma_limit,
                })
            }))
            .filter(|p| p.roles & role != 0)
    }
}

#[derive(Default)]
pub(super) struct MotionGradient {
    pub(super) xx: f64,
    pub(super) xy: f64,
    pub(super) yy: f64,
    pub(super) rx: f64,
    pub(super) ry: f64,
}

impl MotionGradient {
    pub(super) fn add(&mut self, [x, y]: [i32; 2], error: i32) {
        let [x, y] = [f64::from(x), f64::from(y)];
        let error = f64::from(error);
        self.xx += x * x;
        self.xy += x * y;
        self.yy += y * y;
        self.rx += error * x;
        self.ry += error * y;
    }

    pub(super) fn offset(&self, samples: usize, weight: i32, normalization: i32, radius: i16) -> Vector {
        let ridge = (4 * samples * (weight * weight) as usize) as f64;
        let [xx, yy] = [self.xx + ridge, self.yy + ridge];
        let det = xx * yy - self.xy * self.xy;
        let factor = f64::from(8 * normalization) / det.max(1.0);
        let limit = f64::from(radius);
        let step = |n: f64| (n * factor).round().clamp(-limit, limit) as i16;
        Vector {
            x: step(yy * self.rx - self.xy * self.ry),
            y: step(xx * self.ry - self.xy * self.rx),
        }
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn gradient_b_motion(
        &self,
        primary: [&Reference; 2],
        xy: [usize; 2],
        side: usize,
        q: Quantization,
        base: &TemporalUnit,
        policy: BGradientMotion,
    ) -> Option<TemporalUnit> {
        if side < policy.minimum_side
            || !base.coded()
            || base.partition.as_ref().is_some_and(|p| p.motion_partition)
        {
            return None;
        }
        let initial = base.b_motion();
        let changed = self.gradient_b_candidate(primary, xy, side, q, initial, policy)?;
        let refs = self.selected_b_references(primary, changed.indices);
        self.solve_b_motion(refs, xy, side, q, base, changed, false, base.cost)
            .filter(|unit| unit.errors[0] * 100 <= base.errors[0] * policy.luma_limit)
    }

    pub(super) fn gradient_b_candidate(
        &self,
        primary: [&Reference; 2],
        xy: [usize; 2],
        side: usize,
        q: Quantization,
        initial: BMotion,
        policy: BGradientMotion,
    ) -> Option<BMotion> {
        let refs = self.selected_b_references(primary, initial.indices);
        if policy.grid == 8 {
            self.gradient_b_candidates::<8>(refs, xy, side, q, initial, policy)
        } else {
            self.gradient_b_candidates::<4>(refs, xy, side, q, initial, policy)
        }
    }

    pub(super) fn gradient_b_candidates<const N: usize>(
        &self,
        refs: [&Reference; 2],
        [x, y]: [usize; 2],
        side: usize,
        q: Quantization,
        base: BMotion,
        policy: BGradientMotion,
    ) -> Option<BMotion> {
        let plane = &self.planes[0];
        let step = side / N;
        let sample = |list: usize, vector: Vector| {
            if !base.uses(list) {
                return Some([[0; N]; N]);
            }
            let filter = self.reference_filter([x, y], side, vector, false)?;
            Some(filter.predict_sparse_internal::<N>(self.motion_reference(refs[list]).luma(), plane.stride, step))
        };
        let original = [sample(0, base.vectors[0])?, sample(1, base.vectors[1])?];
        let prediction = |a: i32, b: i32| {
            let value = self.b_weight * a + (16 - self.b_weight) * b;
            (if base.lists == 3 {
                (value + 512) >> 10
            } else {
                (value + 256) >> 9
            })
            .clamp(0, 255)
        };
        let source: [[i32; N]; N] = std::array::from_fn(|dy| {
            std::array::from_fn(|dx| {
                plane.original(x + dx * step + step / 2, y + dy * step + step / 2)
            })
        });
        let mut directions = [Vector::ZERO; 2];
        let weights = [self.b_weight, 16 - self.b_weight];
        let divisor = if base.lists == 3 { 16 } else { 8 };
        for (list, out) in directions.iter_mut().enumerate() {
            if !base.uses(list) {
                continue;
            }
            let raster = &refs[list].planes[0];
            let vector = base.vectors[list];
            let [mx, my] = [vector.x, vector.y].map(|v| (isize::from(v) + 2).div_euclid(4));
            let mut gradient = MotionGradient::default();
            let mut samples = 0;
            for (row, pixels) in source.iter().enumerate() {
                let Some(py) = (y + row * step + step / 2)
                    .checked_add_signed(my)
                    .filter(|&i| i > 0 && i < plane.rows - 1)
                else {
                    continue;
                };
                for (col, &target) in pixels.iter().enumerate() {
                    let Some(px) = (x + col * step + step / 2)
                        .checked_add_signed(mx)
                        .filter(|&i| i > 0 && i < plane.stride - 1)
                    else {
                        continue;
                    };
                    let at = py * plane.stride + px;
                    let pixel = |i| i32::from(raster[i]);
                    let [gx, gy] = [
                        pixel(at + 1) - pixel(at - 1),
                        pixel(at + plane.stride) - pixel(at - plane.stride),
                    ];
                    let error = target - prediction(original[0][row][col], original[1][row][col]);
                    gradient.add(
                        [gx * weights[list], gy * weights[list]],
                        error.clamp(-32, 32),
                    );
                    samples += 1;
                }
            }
            *out = gradient.offset(samples, weights[list], divisor, policy.radius);
        }
        if directions == [Vector::ZERO; 2] {
            return None;
        }
        let signal = self.b_signal_model([x, y], side);
        let score = |motion, blocks: &[[[i32; N]; N]; 2]| {
            let mut sse = 0;
            for (y, row) in source.iter().enumerate() {
                for (x, &value) in row.iter().enumerate() {
                    sse += i64::from(value - prediction(blocks[0][y][x], blocks[1][y][x])).pow(2);
                }
            }
            sse * (step * step) as i64 + q.lambda * signal(motion) * policy.signal_weight / 100
        };
        let trials = [
            [directions[0], Vector::ZERO],
            [Vector::ZERO, directions[1]],
            directions,
            directions.map(|v| Vector {
                x: v.x / 2,
                y: v.y / 2,
            }),
        ];
        let mut visited = [[Vector::ZERO; 2]; 4];
        let mut best = (score(base, &original), base);
        for (i, offsets) in trials.into_iter().enumerate() {
            if offsets == [Vector::ZERO; 2] || visited[..i].contains(&offsets) {
                continue;
            }
            visited[i] = offsets;
            let vectors = std::array::from_fn(|l| Vector {
                x: base.vectors[l].x.saturating_add(offsets[l].x),
                y: base.vectors[l].y.saturating_add(offsets[l].y),
            });
            let Some(a) = (if offsets[0] == Vector::ZERO {
                Some(original[0])
            } else {
                sample(0, vectors[0])
            }) else {
                continue;
            };
            let Some(b) = (if offsets[1] == Vector::ZERO {
                Some(original[1])
            } else {
                sample(1, vectors[1])
            }) else {
                continue;
            };
            let choice = BMotion { vectors, ..base };
            let price = score(choice, &[a, b]);
            if price < best.0 {
                best = (price, choice);
            }
        }
        (best.1 != base).then_some(best.1)
    }
}
