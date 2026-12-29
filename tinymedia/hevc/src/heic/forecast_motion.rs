use super::motion::{Interpolation, Vector};

pub(super) const SIDE: usize = 16;
const POINTS: usize = 4;
const STEP: usize = SIDE / POINTS;
const AXES: [(i16, i16); 4] = [(-1, 0), (0, -1), (1, 0), (0, 1)];
const DIAGONALS: [(i16, i16); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];

#[derive(Clone, Copy)]
pub(super) struct LumaRaster<'a> {
    pub samples: &'a [u8],
    pub stride: usize,
    pub size: [usize; 2],
}

impl LumaRaster<'_> {
    pub(super) fn block(self, [x,y]: [usize; 2]) -> [[i32; SIDE]; SIDE] {
        std::array::from_fn(|row| {
            let start = (y + row) * self.stride + x;
            std::array::from_fn(|column| i32::from(self.samples[start + column]))
        })
    }

    pub(super) fn grid(self, [x, y]: [usize; 2]) -> [[i32; POINTS]; POINTS] {
        std::array::from_fn(|row| {
            let start = (y + row * STEP + STEP / 2) * self.stride + x + STEP / 2;
            std::array::from_fn(|column| i32::from(self.samples[start + column * STEP]))
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Match {
    pub vector: Vector,
    pub filter: Interpolation,
    pub sse: u32,
    pub cost: u32,
    grid: [[i32; POINTS]; POINTS],
}

pub(super) fn refine(
    reference: LumaRaster<'_>,
    position: [usize; 2],
    source: &[[i32; POINTS]; POINTS],
    seed: Vector,
    fractional: bool,
) -> Option<Match> {
    let score = |vector: Vector, ceiling: u32| {
        let rate = vector.estimated_bits() as u32;
        if rate >= ceiling { return None; }
        let filter = Interpolation::new(position,SIDE,reference.size,vector,false)?;
        let mut sse = 0;
        let grid = filter.predict_sparse_internal_until::<POINTS>(
            reference.samples, reference.stride, STEP, |row, pixels| {
                for (&a, &b) in source[row].iter().zip(pixels) {
                    sse += a.abs_diff(((b + 32) >> 6).clamp(0,255)).pow(2);
                }
                sse + rate < ceiling
            },
        )?;
        Some(Match { vector, filter, sse, cost: sse + rate, grid })
    };
    let mut best = score(Vector::ZERO,u32::MAX)?;
    let mut visited = [Vector::ZERO; 40];
    let mut count = 1;
    let mut trial = |best: &mut Match, vector| {
        if visited[..count].contains(&vector) { return; }
        visited[count] = vector;
        count += 1;
        if let Some(candidate) = score(vector, best.cost) {
            *best = candidate;
        }
    };
    trial(&mut best, seed);
    for distance in [8, 4, 2, 1] {
        if distance < 4 && !fractional { break; }
        let center = best.vector;
        for (dx,dy) in AXES {
            trial(&mut best, Vector { x: center.x + dx * distance, y: center.y + dy * distance });
        }
        for (dx,dy) in DIAGONALS {
            trial(&mut best, Vector { x: center.x + dx * distance, y: center.y + dy * distance });
        }
    }
    Some(best)
}

/// Compare the best single list against a bidirectional prediction.
pub(super) fn select(
    source: &[[i32; POINTS]; POINTS],
    candidates: [Option<(usize, Match)>; 2],
) -> ([Option<(usize, Match)>; 2], u32) {
    let [Some(a), Some(b)] = candidates else {
        let best = candidates.into_iter().flatten().next();
        return ([best,None], best.map_or(u32::MAX, |(_, m)| m.sse));
    };
    let mut sse = 0;
    for ((source, past), future) in source.iter().zip(a.1.grid).zip(b.1.grid) {
        for ((&pixel, p), q) in source.iter().zip(past).zip(future) {
            sse += pixel.abs_diff(((p + q + 64) >> 7).clamp(0,255)).pow(2);
        }
    }
    let blend_cost = sse + 2 + (a.1.cost - a.1.sse) + (b.1.cost - b.1.sse);
    let single = if a.1.cost <= b.1.cost { a } else { b };
    if blend_cost <= single.1.cost {
        (candidates,sse)
    } else {
        ([Some(single),None],single.1.sse)
    }
}

const SPAN: usize = SIDE + 7;
const TAP_SCALE: i32 = 64 * 64;

pub(super) struct RefinementGradient {
    cells: Vec<[i32; 2]>,
    size: [usize; 2],
    scale: usize,
    columns: usize,
}

impl RefinementGradient {
    pub(super) fn new(size: [usize; 2], scale: usize) -> Self {
        let [width,height] = size.map(|n| n.div_ceil(scale));
        Self { cells: vec![[0;2];width*height], size, scale, columns:width }
    }

    /// Apply the transpose of the interpolation filter. Keep the 2D
    /// kernel separable and accumulate the squared tap weights separately.
    pub(super) fn add(
        &mut self, displacement: Interpolation, error: Option<&[[i32; SIDE]; SIDE]>, weight: i32,
    ) {
        let ([x,y], [horizontal,vertical]) = displacement.tap_plane();
        let (width,height) = (SIDE+horizontal.len()-1,SIDE+vertical.len()-1);
        let mut gradient = [[0; SPAN]; SPAN];
        if let Some(error) = error {
            let mut spread = [[0; SPAN]; SIDE];
            for (src,dst) in error.iter().zip(&mut spread) {
                for (tap,&coefficient) in horizontal.iter().enumerate() {
                    for (&delta,out) in src.iter().zip(&mut dst[tap..]) {
                        *out += coefficient * delta;
                    }
                }
            }
            for (tap,&coefficient) in vertical.iter().enumerate() {
                for (src,dst) in spread.iter().zip(&mut gradient[tap..]) {
                    for (&delta,out) in src[..width].iter().zip(dst) {
                        *out += coefficient * delta;
                    }
                }
            }
        }
        let squared_weights = |axis: &[i32]| {
            let mut count = [0; SPAN];
            for (tap,&coefficient) in axis.iter().enumerate() {
                for out in &mut count[tap..tap+SIDE] {
                    *out += coefficient * coefficient;
                }
            }
            count
        };
        let xx = squared_weights(horizontal);
        let yy = squared_weights(vertical);
        for (dy,row) in gradient[..height].iter().enumerate() {
            let offset = (y + dy) / self.scale * self.columns;
            for (dx,&bias) in row[..width].iter().enumerate() {
                let cell = offset + (x + dx) / self.scale;
                let [sum, support] = &mut self.cells[cell];
                *sum += bias * weight;
                *support += (xx[dx] * yy[dy] * weight * weight + TAP_SCALE/2) / TAP_SCALE;
            }
        }
    }

    pub(super) fn targets(self, strength: i32, prior: i32, floor: i32, usage: Option<i32>) -> Vec<i8> {
        self.cells.into_iter().enumerate().map(|(i,[sum,support])| {
            if support == 0 { return 0; }
            let x = (i % self.columns) * self.scale;
            let y = (i / self.columns) * self.scale;
            let area = ((self.size[0] - x).min(self.scale) * (self.size[1] - y).min(self.scale)) as i32;
            if let Some(threshold) = usage {
                return (support / (TAP_SCALE * area * threshold)).clamp(0,4) as i8;
            }
            let denominator = i64::from(support + TAP_SCALE * area * prior);
            let numerator = 4 * i64::from(sum.abs()) * i64::from(strength);
            if numerator >= i64::from(floor) * denominator { sum.signum() as i8 } else { 0 }
        }).collect()
    }

    pub(super) fn tile_support(&self, side: usize) -> Vec<u32> {
        let [w,h] = self.size.map(|n| n.div_ceil(self.scale));
        let tile = side / self.scale;
        let mut result = Vec::with_capacity(w.div_ceil(tile)*h.div_ceil(tile));
        for y in (0..h).step_by(tile) {
            for x in (0..w).step_by(tile) {
                let [right,bottom] = [(x+tile).min(w),(y+tile).min(h)];
                let mut total = 0u64;
                for row in y..bottom {
                    let line = row * self.columns;
                    total += self.cells[line+x..line+right].iter()
                        .map(|cell| cell[1] as u64).sum::<u64>();
                }
                result.push((total / ((right-x)*(bottom-y)*self.scale*self.scale) as u64) as u32);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refine_recovers_a_fractional_shift_on_a_reconstructed_raster() {
        let size = [64,64];
        let data = (0..64*64).map(|i| ((i*93 + (i/64)*71) % 231) as u8).collect::<Vec<_>>();
        let reference = LumaRaster { samples: &data, size, stride: size[0] };
        let target = Vector{x:1,y:-2};
        let filter = Interpolation::new([16,16], SIDE, size, target, false).unwrap();
        let grid = filter.predict_sparse_internal::<4>(&data,64,4)
            .map(|row| row.map(|v| ((v+32)>>6).clamp(0,255)));
        let result = refine(reference, [16,16], &grid, Vector::ZERO, true).unwrap();
        assert_eq!((result.vector.x,result.vector.y),(target.x,target.y));
        assert_eq!(result.sse,0);
    }

    #[test]
    fn transpose_matches_direct_signed_and_squared_taps() {
        let size = [48,48];
        for vector in [Vector::ZERO,Vector{x:-3,y:1},Vector{x:3,y:-2},Vector{x:0,y:2}] {
            let filter = Interpolation::new([16,16],SIDE,size,vector,false).unwrap();
            let mut actual = RefinementGradient::new(size,2);
            let mut expected = vec![[0i64,0i64];actual.cells.len()];
            let error = std::array::from_fn(|r| std::array::from_fn(|c| ((r*13+c*17)%11) as i32-5));
            let ([x,y],[horizontal,vertical]) = filter.tap_plane();
            for (dy,row) in error.iter().enumerate() {
                for (dx,&diff) in row.iter().enumerate() {
                    for (j,&b) in vertical.iter().enumerate() {
                        for (i,&a) in horizontal.iter().enumerate() {
                            let [sum,curvature] = &mut expected[(y+dy+j)/2*24+(x+dx+i)/2];
                            *sum += i64::from(2*a*b*diff);
                            *curvature += i64::from((2*a*b).pow(2));
                        }
                    }
                }
            }
            actual.add(filter,Some(&error),2);
            for (&[sum,support], [want,curvature]) in actual.cells.iter().zip(expected) {
                assert_eq!(i64::from(sum),want);
                assert!((i64::from(support) - (curvature + 2048) / 4096).abs() <= 2);
            }
        }
    }
}
