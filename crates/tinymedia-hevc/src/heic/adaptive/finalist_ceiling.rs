use super::*;

pub(super) fn finalist_residual_ceiling<const N: usize>(
    residual: &[[i32; N]; N],
    depth: u8,
    kind: Kind,
    rate: Option<ResidualRate>,
    lambda: i64,
    original_limit: i64,
    acceptance_limit: i64,
) -> i64 {
    if let Some(rate) = rate {
        // Post-quantization refits may rescue a more expensive starting point.
        if rate.chroma && depth == 8 && kind == Kind::Dct && rate.chroma_rd.is_some_and(|policy| {
            !policy.late && N >= policy.minimum_side && (1 << u8::from(rate.chroma_intra)) & policy.scope != 0
        }) {
            #[cfg(r301_plane_trace)]
            note_b_ceiling::<N>(1);
            return original_limit;
        }
        if rate.zero.is_some_and(|settings| settings.allowance[usize::from(rate.chroma)] != 0) {
            let mut zero_cost = lambda;
            for row in residual {
                zero_cost += row.iter().map(|&sample| i64::from(sample).pow(2)).sum::<i64>();
                if zero_cost >= acceptance_limit {
                    #[cfg(r301_plane_trace)]
                    note_b_ceiling::<N>(0);
                    return acceptance_limit;
                }
            }
            #[cfg(r301_plane_trace)]
            note_b_ceiling::<N>(2);
            return original_limit;
        }
    }
    #[cfg(r301_plane_trace)]
    note_b_ceiling::<N>(0);
    acceptance_limit
}

#[cfg(r301_plane_trace)]
pub(super) static FINALIST_PLANES: [[[AtomicU64; 4]; 3]; 4] =
    [const { [const { [const { AtomicU64::new(0) }; 4] }; 3] }; 4];
#[cfg(r301_plane_trace)]
pub(super) static FINALIST_CEILINGS: [[AtomicU64; 3]; 4] =
    [const { [const { AtomicU64::new(0) }; 3] }; 4];

#[cfg(r301_plane_trace)]
pub(super) fn note_b_finalist_plane<const N: usize>(
    component: usize, result: Option<&SolvedBlock<N>>, cost_limit: i64, error_limit: i64,
) {
    let outcome = match result {
        None => 0,
        Some(result) if result.cost >= cost_limit => 1,
        Some(result) if result.distortion > error_limit => 2,
        Some(_) => 3,
    };
    FINALIST_PLANES[(N.ilog2() - 2) as usize][component][outcome].fetch_add(1, Ordering::Relaxed);
}

#[cfg(r301_plane_trace)]
pub(super) fn note_b_ceiling<const N: usize>(outcome: usize) {
    FINALIST_CEILINGS[(N.ilog2() - 2) as usize][outcome].fetch_add(1, Ordering::Relaxed);
}

#[cfg(r301_plane_trace)]
pub(super) fn print_b_finalist_stats() {
    for (index, planes) in FINALIST_PLANES.iter().enumerate() {
        let values = planes.each_ref().map(|plane| plane.each_ref().map(|count| count.load(Ordering::Relaxed)));
        eprintln!("R301_PLANES {} {:?}", 4 << index, values);
        eprintln!("R301_CEILING {} {:?}", 4 << index,
            FINALIST_CEILINGS[index].each_ref().map(|count| count.load(Ordering::Relaxed)));
    }
}
