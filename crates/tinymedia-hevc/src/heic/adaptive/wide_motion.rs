use super::*;

#[derive(Clone, Copy)]
pub(super) struct SharedWideMotion {
    pub(super) radius: i16,
    pub(super) finalists: usize,
    pub(super) minimum_saving: Option<i64>,
}

impl SharedWideMotion {
    pub(super) fn for_picture(poc: u8) -> Option<Self> {
        let (pictures, motion) = crate::scoped_once!(Option<(Vec<u8>, SharedWideMotion)>, || {
            let raw = crate::preset::tuning_var("R289_WIDE_MOTION").ok()?;
            let (pictures, search) = raw.split_once(';')?;
            let pictures = pictures.split(',').map(str::parse).collect::<Result<Vec<_>, _>>().ok()?;
            let mut settings = search.split(',');
            Some((pictures, Self {
                radius: settings.next()?.parse::<i16>().ok()?.clamp(1, 8) * 4,
                finalists: settings.next()?.parse::<usize>().ok()?.clamp(1, 4),
                minimum_saving: settings.next().and_then(|value| value.parse::<i64>().ok())
                    .map(|value| value.clamp(1, 128)),
            }))
        })?;
        pictures.contains(&poc).then_some(motion)
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn shared_wide_motions(
        &self, xy: [usize; 2], tiles: [[usize; 2]; 4], merges: &[BMotion],
        q: Quantization, settings: SharedWideMotion,
    ) -> Vec<BMotion> {
        let signal = self.b_signal_model(xy, WIDE_CTU);
        let cost = |motion: BMotion| {
            let past = PastMotion { vector: motion.vectors[0], older: false };
            let error = tiles.iter().try_fold(0, |sum, &tile| {
                let (reference, prediction) = self.inter_prediction_for_motion(tile, CTU, past, motion)?;
                Some(sum + self.wide_luma_sampled_error(tile, reference, &prediction))
            })?;
            // One sample represents 64 luma pixels. The whole-unit trial
            // gives luma twice the chroma distortion weight.
            Some(128 * error + q.lambda * signal(motion))
        };
        let mut tested = Vec::with_capacity(64);
        let mut ranked = Vec::with_capacity(32);
        let mut offer = |motion: BMotion, ranked: &mut Vec<(i64, BMotion)>| {
            if tested.contains(&motion) { return; }
            tested.push(motion);
            if let Some(score) = cost(motion) {
                ranked.push((score, motion));
            }
        };
        for &motion in merges {
            offer(motion, &mut ranked);
            if motion.lists == 3 {
                for list in 0..2 {
                    let mut single = motion;
                    single.lists = 1 << list;
                    single.indices[1 - list] = 0;
                    single.vectors[1 - list] = Vector::ZERO;
                    offer(single, &mut ranked);
                }
            }
        }
        for step in [settings.radius, 4, 1] {
            let Some(&(_, seed)) = ranked.iter().min_by_key(|(score, _)| *score) else { break; };
            for active in [1, 2, 3] {
                if seed.lists & active != active { continue; }
                for [dx, dy] in [[step, 0], [-step, 0], [0, step], [0, -step]] {
                    let mut motion = seed;
                    for (list, vector) in motion.vectors.iter_mut().enumerate() {
                        if active & (1 << list) != 0 {
                            vector.x = vector.x.saturating_add(dx);
                            vector.y = vector.y.saturating_add(dy);
                        }
                    }
                    offer(motion, &mut ranked);
                }
            }
        }
        ranked.sort_by_key(|(score, _)| *score);
        ranked.into_iter().map(|(_, motion)| motion)
            .filter(|motion| !merges.contains(motion)).take(settings.finalists).collect()
    }
}
