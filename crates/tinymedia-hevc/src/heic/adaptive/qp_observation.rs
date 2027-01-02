use super::*;

pub(super) struct QuantizerObservation {
    pub(super) observe: [bool; 256],
    pub(super) replay: HashMap<[u16; 3], u8>,
}

impl QuantizerObservation {
    pub(super) fn config() -> &'static Self {
        static SETTING: OnceLock<QuantizerObservation> = OnceLock::new();
        SETTING.get_or_init(|| {
            let mut observe = [false; 256];
            if let Ok(scope) = crate::preset::tuning_var("R348_QP_OBSERVE") {
                let (first, last) = scope.split_once('-').expect("first and last pictures");
                let first = first.parse::<u8>().expect("first observed picture");
                let last = last.parse::<u8>().expect("last observed picture");
                observe[usize::from(first)..=usize::from(last)].fill(true);
            }
            let mut replay = HashMap::new();
            if let Some(path) = crate::preset::tuning_var_os("R348_CTUS_QP") {
                let rows = std::fs::read_to_string(path).expect("read CTU quantizer replay");
                for row in rows.lines() {
                    let mut fields = row.split_ascii_whitespace();
                    let key = std::array::from_fn(|_| fields.next().unwrap().parse::<u16>().unwrap());
                    let qp = fields.next().unwrap().parse::<u8>().unwrap();
                    assert!(key[0] <= 255 && key[1] % 32 == 0 && key[2] % 32 == 0 && qp <= 51);
                    assert!(fields.next().is_none() && replay.insert(key, qp).is_none());
                }
            }
            Self { observe, replay }
        })
    }

    pub(super) fn target(&self, picture: u8, [x, y]: [usize; 2]) -> Option<u8> {
        if self.replay.is_empty() {
            return None;
        }
        let key = [u16::from(picture), u16::try_from(x).ok()?, u16::try_from(y).ok()?];
        self.replay.get(&key).copied()
    }
}
