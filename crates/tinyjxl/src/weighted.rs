//! Stateful JPEG XL Modular weighted prediction with the default header parameters.

const fn reciprocals() -> [i64; 64] {
    let mut values = [0; 64];
    let mut i = 0;
    while i < values.len() {
        values[i] = (1 << 24) / (i as i64 + 1);
        i += 1;
    }
    values
}

const RECIPROCAL: [i64; 64] = reciprocals();

#[derive(Clone, Copy, Default)]
struct Error {
    signed: i32,
    magnitude: [u32; 4],
}

pub(super) struct Predictor {
    prev: Vec<Error>,
    row: Vec<Error>,
}

pub(super) struct Estimate {
    candidates: [i32; 4],
    raw: i32,
    pub(super) context: i16,
}

impl Estimate {
    pub(super) fn sample(&self) -> i16 {
        ((self.raw + 3) >> 3) as i16
    }
}

impl Predictor {
    pub fn new(width: usize) -> Self {
        Self {
            prev: vec![Error::default(); width + 1],
            row: vec![Error::default(); width + 1],
        }
    }

    pub fn predict(
        &mut self,
        x: usize,
        sample: i16,
        west: i16,
        north: i16,
        north_right: i16,
    ) -> (i16, i16) {
        let estimate = self.estimate(x, west, north, north_right);
        self.update(x, sample, &estimate);
        (estimate.sample(), estimate.context)
    }

    pub(super) fn estimate(
        &self,
        x: usize,
        west: i16,
        north: i16,
        north_right: i16,
    ) -> Estimate {
        let width = self.row.len() - 1;
        let left = self.row[x.saturating_sub(1)].signed * i32::from(x != 0);
        let above = self.prev[x];
        let northwest = self.prev[x.saturating_sub(1)];
        let northeast = self.prev[(x + 1).min(width - 1)];
        let [north, west, right] = [north, west, north_right].map(|v| i32::from(v) * 8);

        let sum = left + above.signed;
        let candidates = [
            west + right - north,
            north - ((sum + northeast.signed) >> 1),
            west - (((sum + northwest.signed) * 10) >> 5),
            north - (((northwest.signed + above.signed + northeast.signed) * 7) >> 5),
        ];
        let mut weights = std::array::from_fn::<u32, 4, _>(|i| {
            let error = above.magnitude[i] + northwest.magnitude[i] + northeast.magnitude[i];
            let shift = (error + 1).ilog2().saturating_sub(5);
            let nominal = if i == 0 { 13 } else { 12 };
            4 + ((nominal * RECIPROCAL[(error >> shift) as usize] as u32) >> shift)
        });
        let shift = weights.iter().sum::<u32>().ilog2() - 4;
        for weight in &mut weights {
            *weight >>= shift;
        }
        let weight_sum = weights.iter().sum::<u32>() as usize;
        let weighted = candidates
            .into_iter()
            .zip(weights)
            .map(|(p, w)| i64::from(p) * i64::from(w))
            .sum::<i64>();
        let weighted = (weighted + (weight_sum as i64 >> 1) - 1) * RECIPROCAL[weight_sum - 1];
        let mut prediction = (weighted >> 24) as i32;
        if ((above.signed ^ left) | (above.signed ^ northwest.signed)) <= 0 {
            prediction = prediction.clamp(west.min(right).min(north), west.max(right).max(north));
        }

        let context = [left, above.signed, northwest.signed, northeast.signed]
            .into_iter()
            .reduce(|a, b| if a.abs() >= b.abs() { a } else { b })
            .unwrap();
        Estimate {
            candidates,
            raw: prediction,
            context: context as i16,
        }
    }

    pub(super) fn update(&mut self, x: usize, sample: i16, estimate: &Estimate) {
        let actual = i32::from(sample) * 8;
        self.row[x].signed = estimate.raw - actual;
        for (i, candidate) in estimate.candidates.into_iter().enumerate() {
            let error = (candidate.abs_diff(actual) + 3) >> 3;
            self.row[x].magnitude[i] = error;
            self.prev[x + 1].magnitude[i] += error;
        }
    }

    pub fn end_row(&mut self) {
        std::mem::swap(&mut self.row, &mut self.prev);
    }
}
