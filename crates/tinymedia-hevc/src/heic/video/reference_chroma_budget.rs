use super::*;

#[derive(Clone, Copy)]
pub(super) struct ChromaOffsetOffer {
    pub(super) step: i8,
    pub(super) saved_rate: u64,
    pub(super) added_error: u64,
}

pub(super) fn reference_chroma_offsets(
    source: [&[u8]; 2],
    predictor: &Reference,
    size: [usize; 2],
    padded_width: usize,
    luma_qp: u8,
    nominal_qp: u8,
    chroma_offsets: [i8; 2],
) -> [i8; 2] {
    // Keep more of the precision intentionally allocated to a reference
    // whose luma QP has a larger reduction from the track's nominal QP.
    let extra_protection = nominal_qp.saturating_sub(luma_qp).saturating_sub(2);
    let max_step = 3u8.saturating_sub(extra_protection.saturating_mul(2));
    let [width, height] = size.map(|n| n / 2);
    if max_step == 0 || width < 4 || height < 4 {
        return [0; 2];
    }
    let stride = padded_width / 2;
    let [_, cb, cr] = predictor.planes();
    let mut offers: [Option<ChromaOffsetOffer>; 2] = std::array::from_fn(|component| {
        let predicted = [cb, cr][component];
        let offset = i16::from(chroma_offsets[component]);
        let tables = [0, 1, 2, 3].map(|step| {
            let index = (i16::from(luma_qp) + offset + step).clamp(0, 57);
            coefficient_costs(crate::heic::encode::chroma_qp(index as u8))
        });
        let mut totals = [[0_u64; 2]; 4];
        for y in (0..=height - 4).step_by(16) {
            for x in (0..=width - 4).step_by(16) {
                let patch = |plane: &[u8], stride: usize| {
                    std::array::from_fn(|i| plane[(y + i / 4) * stride + x + i % 4])
                };
                let samples = patch(source[component], width);
                let prediction = patch(predicted, stride);
                let magnitudes = proxy_transformed_magnitudes(&samples, prediction);
                for (total, table) in totals.iter_mut().zip(tables) {
                    for magnitude in magnitudes {
                        let entry = table.magnitudes[magnitude as usize];
                        total[0] += u64::from(entry.rate);
                        total[1] += u64::from(entry.error);
                    }
                }
            }
        }
        let [base_rate, base_error] = totals[0];
        // Keep a useful rate reduction and limit the sampled quantization
        // error to twice the current estimate, independently in each plane.
        (1..=max_step).rev().find_map(|step| {
            let [rate, error] = totals[usize::from(step)];
            (rate * 8 < base_rate * 7 && error <= 2 * base_error).then(|| ChromaOffsetOffer {
                step: step as i8,
                saved_rate: base_rate - rate,
                added_error: error.saturating_sub(base_error),
            })
        })
    });
    // Both planes participate in the luma mode decision. On anchors given
    // extra precision, spend the budget on the stronger single-plane offer.
    if extra_protection != 0 && let [Some(cb), Some(cr)] = offers {
        let cb_score = u128::from(cb.saved_rate) * u128::from(cr.added_error + 1);
        let cr_score = u128::from(cr.saved_rate) * u128::from(cb.added_error + 1);
        let weaker = usize::from(cb_score >= cr_score);
        offers[weaker] = None;
    }
    offers.map(|offer| offer.map_or(0, |choice| choice.step))
}
