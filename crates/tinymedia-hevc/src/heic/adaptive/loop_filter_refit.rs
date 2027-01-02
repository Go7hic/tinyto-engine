use super::*;

pub(super) struct LoopFilterRefit {
    pub(super) roles: u8,
    pub(super) rate_percent: i64,
    pub(super) offsets: Vec<[i8; 2]>,
    pub(super) pictures: Vec<u8>,
    pub(super) trace: bool,
}

impl LoopFilterRefit {
    pub(super) fn for_picture(role: u8, poc: u8) -> Option<&'static Self> {
        static POLICY: OnceLock<Option<LoopFilterRefit>> = OnceLock::new();
        let policy = POLICY.get_or_init(|| {
            let raw = crate::preset::tuning_var("R274_FILTER_TRIALS").ok()?;
            let mut fields = raw.split(',');
            let roles = fields.next()?.parse::<u8>().ok()? & 14;
            let rate_percent = fields.next()?.parse::<i64>().ok()?.clamp(0, 400);
            let mut offsets = Vec::new();
            for field in fields.take(8) {
                let (beta, tc) = field.split_once(':')?;
                let beta = beta.parse::<i8>().ok()?;
                let tc = tc.parse::<i8>().ok()?;
                if !(-6..=6).contains(&beta) || !(-6..=6).contains(&tc) {
                    return None;
                }
                if !offsets.contains(&[beta, tc]) {
                    offsets.push([beta, tc]);
                }
            }
            let pictures = crate::preset::tuning_var("R274_FILTER_PICTURES").ok().map_or_else(Vec::new, |raw| {
                raw.split(',').map(|field| field.parse().expect("filter trial picture")).collect()
            });
            (roles != 0 && !offsets.is_empty()).then_some(Self {
                roles, rate_percent, offsets, pictures,
                trace: crate::preset::tuning_var("R274_FILTER_TRACE").as_deref() == Ok("1"),
            })
        }).as_ref()?;
        (role & policy.roles != 0 && (policy.pictures.is_empty() || policy.pictures.contains(&poc)))
            .then_some(policy)
    }
}

pub(super) fn refilter_error<T: Copy + Into<i32>>(planes: &[Plane<'_, T>; 3], pixels: &[Vec<u8>; 3]) -> [i64; 3] {
    std::array::from_fn(|i| {
        let plane = &planes[i];
        plane.source.chunks_exact(plane.width).take(plane.height)
            .zip(pixels[i].chunks_exact(plane.stride))
            .flat_map(|(source, row)| source.iter().zip(row))
            .map(|(&source, &reconstructed)| i64::from(source.into() - i32::from(reconstructed)).pow(2))
            .sum()
    })
}

impl WideSaoPicture {
    pub(super) fn refit_deblocking<T: Copy + Into<i32>>(
        &self, refit: &LoopFilterRefit, headers: &[([i8; 2], Bits)], original: &[Vec<u8>; 3],
        edges: &DeblockEdges, chroma_offsets: [i8; 2], neutral_chroma: bool,
        context: (u8, &[u8], usize, FullSaoPolicy, u8, bool),
        planes: &mut [Plane<'_, T>; 3], decoded: &mut [Vec<u8>; 3], mut sample: Vec<u8>,
    ) -> Result<Vec<u8>, WriteError> {
        let (kind, record, side, sao, poc, wpp) = context;
        let base_error = refilter_error(planes, decoded);
        let cost = |size: usize, [y, cb, cr]: [i64; 3]| {
            100 * (4 * y + cb + cr) + 8 * size as i64 * self.lambda * refit.rate_percent
        };
        let mut best = cost(sample.len(), base_error);
        let mut pixels = original.clone();
        for (offsets, header) in headers {
            for (plane, input) in pixels.iter_mut().zip(original) {
                plane.copy_from_slice(input);
            }
            edges.apply(&mut pixels, chroma_offsets, neutral_chroma, *offsets);
            load_sao_input(planes, &pixels);
            let trial = if wpp {
                self.rewrite_full_wpp(header.clone(), kind, record, planes, &mut pixels,
                    side, FullSaoPolicy { trace: false, ..sao }, poc)?
            } else {
                self.rewrite_full(&header.bytes, kind, record, planes, &mut pixels,
                    side, FullSaoPolicy { trace: false, ..sao }, poc)?
            };
            let error = refilter_error(planes, &pixels);
            let score = cost(trial.len(), error);
            let accepted = error[0] <= base_error[0] && score < best;
            if refit.trace {
                eprintln!("R274_FILTER\t{poc}\t{}\t{}\t{}\t{}\t{base_error:?}\t{error:?}\t{accepted}",
                    offsets[0], offsets[1], sample.len(), trial.len());
            }
            if accepted {
                best = score;
                sample = trial;
                std::mem::swap(decoded, &mut pixels);
            }
        }
        Ok(sample)
    }
}

pub(super) fn load_sao_input<T>(planes: &mut [Plane<'_, T>; 3], raster: &[Vec<u8>; 3]) {
    for (plane, decoded) in planes.iter_mut().zip(raster) {
        for (destination, &sample) in plane.reconstructed.iter_mut().zip(decoded) {
            *destination = i16::from(sample);
        }
    }
}
