use super::*;

// Measure alternatives against the same reconstructed references as the primary
// encode. The alternate samples never enter the reference picture set.
pub(super) struct LeafSourceTrial {
    pub(super) parameters: [i16; 5],
    pub(super) filtered: std::cell::OnceCell<Option<[Option<Vec<u8>>; 3]>>,
}

pub(super) struct LeafSourceTrials {
    pub(super) directory: std::path::PathBuf,
    pub(super) parameters: Vec<[i16; 5]>,
}

impl LeafSourceTrials {
    pub(super) fn read() -> Result<Option<&'static Self>, WriteError> {
        static TRIALS: OnceLock<Result<Option<LeafSourceTrials>, WriteError>> = OnceLock::new();
        match TRIALS.get_or_init(|| {
            let Some(directory) = crate::preset::tuning_var_os("R475_LEAF_TRIALS") else {
                return Ok(None);
            };
            let directory = std::path::PathBuf::from(directory);
            let parameters = crate::preset::tuning_var("R475_TRIAL_FILTERS")
                .ok()
                .and_then(|value| value.split(';').map(parse_leaf_filter_parameters).collect::<Option<Vec<_>>>())
                .filter(|entries| !entries.is_empty())
                .ok_or(WriteError::Configuration)?;
            if !directory.is_dir() || TemporalSourceFilter::read().is_none() {
                return Err(WriteError::Configuration);
            }
            Ok(Some(Self { directory, parameters }))
        }) {
            Ok(trials) => Ok(trials.as_ref()),
            Err(error) => Err(*error),
        }
    }

    pub(super) fn write(&self, index: usize, poc: u8, sample: &[u8]) -> Result<(), WriteError> {
        use std::io::Write;
        let path = self.directory.join(format!("{index}-{poc}.sample"));
        std::fs::OpenOptions::new().write(true).create_new(true).open(&path)
            .and_then(|mut file| file.write_all(sample))
            .map_err(|error| {
                eprintln!("write {}: {error}", path.display());
                WriteError::Sample
            })
    }
}
