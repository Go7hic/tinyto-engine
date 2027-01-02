use super::*;

#[derive(Clone, Copy)]
pub(super) struct AnchorInterAdmission {
    pub(super) span: [i32; 2],
    pub(super) luma_step: i64,
    pub(super) chroma_step: i64,
    pub(super) structure: i64,
    pub(super) shadow: bool,
    pub(super) trace: bool,
}

impl AnchorInterAdmission {
    pub(super) fn get() -> Option<Self> {
        crate::scoped_once!(Option<AnchorInterAdmission>, || {
            let value = crate::preset::tuning_var("R193_ANCHOR_INTER").ok()?;
            let mut fields = value.split(',');
            let first = fields.next()?.parse::<i32>().ok()?.clamp(1, 32);
            let last = fields.next()?.parse::<i32>().ok()?.clamp(first, 32);
            Some(Self {
                span: [first, last],
                luma_step: fields.next()?.parse::<i64>().ok()?.clamp(1, 1000),
                chroma_step: fields.next()?.parse::<i64>().ok()?.clamp(0, 1000),
                structure: fields.next()?.parse::<i64>().ok()?.clamp(0, 20),
                shadow: fields.next() == Some("shadow"),
                trace: crate::preset::tuning_var("R193_INTER_TRACE").as_deref() == Ok("1"),
            })
        })
    }
}

impl<T: Copy + Into<i32>> Picture<'_, T> {
    pub(super) fn admit_anchor_inter(
        &self, [x, y]: [usize; 2], side: usize, q: Quantization,
        inter: &TemporalUnit, intra: &CodingUnit,
    ) -> bool {
        let Some(policy) = AnchorInterAdmission::get() else { return false; };
        let Some([[span, _], [older, _]]) = self.bi_distance else { return false; };
        if self.depth != 8 || older <= 0 || !(policy.span[0]..=policy.span[1]).contains(&span) {
            return false;
        }
        let [luma, cb, cr] = std::array::from_fn(|i| inter.errors[i] - intra.errors[i]);
        let area = (side * side) as i64;
        let saving = intra.cost - inter.cost + luma + cb + cr;
        let limited = luma * 1000 <= area * policy.luma_step
            && 4000 * cb.max(cr) <= area * policy.chroma_step;
        let worthwhile = saving >= 2 * q.lambda
            && saving > 3 * luma.max(0) + 8 * (cb.max(0) + cr.max(0));
        let quality = || {
            let plane = &self.planes[0];
            fn compare<const N: usize, T: Copy + Into<i32>>(
                plane: &Plane<'_, T>, [x, y]: [usize; 2], inter: &[u8], threshold: i64,
            ) -> bool {
                let original = std::array::from_fn(|dy| std::array::from_fn(|dx| {
                    let sample = plane.reconstructed[(y + dy) * plane.stride + x + dx];
                    debug_assert!(sample >= 0);
                    i32::from(sample)
                }));
                let trial = std::array::from_fn(|dy| std::array::from_fn(|dx| {
                    i32::from(inter[dy * N + dx])
                }));
                texture_permits(&plane.source_block::<N>(x, y), &original, &trial, threshold, 8)
            }

            let prediction = &inter.samples[0];
            match side {
                8 => compare::<8, _>(plane, [x, y], prediction, policy.structure),
                16 => compare::<16, _>(plane, [x, y], prediction, policy.structure),
                32 => compare::<32, _>(plane, [x, y], prediction, policy.structure),
                _ => false,
            }
        };
        let allowed = limited && worthwhile && quality();
        if policy.trace {
            eprintln!(
                "R193_ADMIT\t{span}\t{x}\t{y}\t{side}\t{saving}\t{}\t{luma}\t{cb}\t{cr}\t{limited}\t{worthwhile}\t{allowed}",
                q.lambda,
            );
        }
        allowed && !policy.shadow
    }
}
