use super::*;

#[cfg(r358_rate_replay)]
pub(super) const RESIDUAL_STATE_BYTES: usize = 115;

#[cfg(r358_rate_replay)]
impl ResidualContexts {
    pub(in crate::heic) fn snapshot_bytes(self) -> [u8; RESIDUAL_STATE_BYTES] {
        let mut state = [0; RESIDUAL_STATE_BYTES];
        let blocks = [
            self.last_x.as_slice(), self.last_y.as_slice(), self.group.as_slice(),
            self.significant.as_slice(), self.greater_one.as_slice(), self.greater_two.as_slice(),
            self.skip.as_slice(),
        ];
        for (target, context) in state[..114].iter_mut().zip(blocks.into_iter().flatten()) {
            *target = context.portable_state();
        }
        state[114] = u8::from(self.hide_signs);
        state
    }

    pub(in crate::heic) fn restored_snapshot(state: &[u8; RESIDUAL_STATE_BYTES]) -> Self {
        fn restore<const N: usize>(state: &mut &[u8]) -> [Context; N] {
            let (prefix, rest) = state.split_at(N);
            *state = rest;
            std::array::from_fn(|index| Context::from_portable_state(prefix[index]))
        }
        let mut input = state.as_slice();
        let mut result = Self {
            last_x: restore(&mut input),
            last_y: restore(&mut input),
            group: restore(&mut input),
            significant: restore(&mut input),
            greater_one: restore(&mut input),
            greater_two: restore(&mut input),
            skip: restore(&mut input),
            hide_signs: false,
        };
        assert!(input.len() == 1 && input[0] <= 1);
        result.hide_signs = input[0] != 0;
        result
    }
}

#[cfg(all(test, r358_rate_replay))]
#[test]
fn snapshot_round_trips_the_residual_coder_state() {
    for qp in [1, 23, 37, 51] {
        for init in 0..3 {
            let mut original = ResidualContexts::with_init_type(qp, true, init);
            let mut levels = [[0; 8]; 8];
            levels[0][0] = -3;
            levels[1][1] = 1;
            levels[4][4] = -2;
            let mut first = Cabac::counter(384);
            original.write_block(&mut first, &levels, true, Scan::Diagonal, None, false);
            let bytes = original.snapshot_bytes();
            let mut restored = ResidualContexts::restored_snapshot(&bytes);
            assert_eq!(restored.snapshot_bytes(), bytes);
            let mut second = Cabac::counter(311);
            let mut third = Cabac::counter(311);
            original.write_block(&mut second, &levels, true, Scan::Diagonal, None, false);
            restored.write_block(&mut third, &levels, true, Scan::Diagonal, None, false);
            assert_eq!(original.snapshot_bytes(), restored.snapshot_bytes());
            assert_eq!(second.bits_q8(311), third.bits_q8(311));
        }
    }
}
