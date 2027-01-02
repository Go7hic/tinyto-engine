use super::*;

#[derive(Clone, Copy)]
pub(super) enum ResidualReplay {
    Disabled,
    Trace,
    Replay,
}

impl ResidualReplay {
    pub(super) fn for_picture(poc: u8, final_pass: bool) -> Self {
        if !final_pass { return Self::Disabled; }
        let interval = (&crate::scoped_once!(Option<(u8, u8)>, || {
            let value = crate::preset::tuning_var("R358_RATE_TRACE").ok()?;
            let (first, last) = value.split_once('-')?;
            Some((first.parse().ok()?, last.parse().ok()?))
        }));
        if interval.is_some_and(|(first,last)| (first..=last).contains(&poc)) {
            return Self::Trace;
        }
        if crate::scoped_once!(bool, || crate::preset::tuning_var_os("R358_RATE_REPLAY").is_some()) {
            return Self::Replay;
        }
        Self::Disabled
    }

    pub(super) fn apply(self, poc: u8, [x, y]: [usize; 2], snapshot: &mut ResidualSnapshot) {
        match self {
            Self::Disabled => (),
            Self::Trace => {
                use std::fmt::Write as _;
                let mut log = format!("R358_RATE\t{poc}\t{x}\t{y}\t{}\t", snapshot.range);
                for context in snapshot.contexts {
                    for byte in context.snapshot_bytes() {
                        write!(&mut log, "{byte:02x}").unwrap();
                    }
                }
                eprintln!("{log}");
            }
            Self::Replay => {
                let key = [u16::from(poc), x.try_into().unwrap(), y.try_into().unwrap()];
                if let Some(value) = residual_reference_prices().get(&key) {
                    *snapshot = *value;
                }
            }
        }
    }
}

pub(super) fn residual_reference_prices() -> &'static HashMap<[u16; 3], ResidualSnapshot> {
    static PRICES: OnceLock<HashMap<[u16; 3], ResidualSnapshot>> = OnceLock::new();
    PRICES.get_or_init(|| {
        const STRIDE: usize = 7 + 230;
        let path = crate::preset::tuning_var_os("R358_RATE_REPLAY").expect("residual price replay");
        let data = std::fs::read(path).expect("read residual price replay");
        assert_eq!(&data[..8], b"R358RATE");
        assert_eq!((data.len() - 8) % STRIDE, 0);
        let mut values = HashMap::new();
        for row in data[8..].chunks_exact(STRIDE) {
            let word = |at| u16::from_le_bytes([row[at],row[at+1]]);
            let key = [u16::from(row[0]), word(1), word(3)];
            let range = word(5);
            assert!((256..512).contains(&range) && key[1] % 32 == 0 && key[2] % 32 == 0);
            let contexts = [7,122].map(|offset| {
                ResidualContexts::restored_snapshot(row[offset..offset+115].try_into().unwrap())
            });
            assert!(values.insert(key, ResidualSnapshot { contexts, range }).is_none());
        }
        values
    })
}
