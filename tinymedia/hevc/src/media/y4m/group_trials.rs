use std::{collections::BTreeMap, fs::{self, File}, io::Write, path::{Path, PathBuf}, sync::Arc};

use super::{finalize_reordered, GroupQuantization};
use super::super::mp4;
use crate::{EncodeError, VideoSettings, heic::{ReorderedGroup, VideoPictures}};

struct Choice {
    name: String,
    plan: Vec<GroupQuantization>,
}

struct Job {
    metadata: ReorderedGroup<'static>,
    end: usize,
    following: usize,
    filter: bool,
    previous_luma: Option<usize>,
}

type GroupSamples = Vec<(usize, Vec<u8>)>;

struct MovieChoice<'a> {
    choice: &'a Choice,
    prefix: Vec<Arc<GroupSamples>>,
}

pub(super) struct Trials {
    directory: PathBuf,
    choices: Vec<Choice>,
    seed: Option<(VideoPictures, Vec<u8>)>,
    jobs: Vec<Job>,
    frames: BTreeMap<usize, Box<[u8]>>,
    frame_bytes: usize,
}

fn invalid() -> EncodeError {
    EncodeError::Y4m("group trials require distinct names and complete plans for one hierarchical GOP")
}

impl Trials {
    pub(super) fn read() -> Result<Option<Self>, EncodeError> {
        let Some(path) = crate::preset::tuning_var_os("TINYTO_GROUP_TRIALS") else { return Ok(None); };
        let path = Path::new(&path);
        let content = fs::read_to_string(path)?;
        let mut choices: Vec<Choice> = Vec::new();
        for line in content.lines() {
            let (name, plan) = line.split_once('\t').ok_or_else(invalid)?;
            if name.is_empty() || name.len() > 64 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                || choices.iter().any(|entry| entry.name == name)
            {
                return Err(invalid());
            }
            let plan = plan.split(';').map(str::parse).collect::<Result<Vec<_>, _>>().map_err(|_| invalid())?;
            choices.push(Choice { name: name.into(), plan });
        }
        if choices.is_empty() || choices.len() > 64 {
            return Err(invalid());
        }
        Ok(Some(Self { directory: path.parent().ok_or_else(invalid)?.into(), choices,
            seed: None, jobs: Vec::new(), frames: BTreeMap::new(), frame_bytes: 0 }))
    }

    fn remember(&mut self, index: usize, pixels: &[u8]) -> Result<(), EncodeError> {
        if let std::collections::btree_map::Entry::Vacant(slot) = self.frames.entry(index) {
            self.frame_bytes += pixels.len();
            if self.frame_bytes > 128 * 1024 * 1024 {
                return Err(EncodeError::Y4m("trial source window exceeds 128 MiB"));
            }
            slot.insert(pixels.into());
        }
        Ok(())
    }

    pub(super) fn start(&mut self, encoder: &VideoPictures, sample: &[u8], pixels: &[u8]) -> Result<(), EncodeError> {
        if self.seed.is_some() {
            return Err(invalid());
        }
        self.seed = Some((encoder.fork_reordered()?, sample.to_vec()));
        self.remember(0, pixels)
    }

    pub(super) fn capture(&mut self, group: ReorderedGroup<'_>) -> Result<(), EncodeError> {
        let previous = usize::from(group.previous_poc);
        if !group.hierarchy || !group.planned_span || previous != self.jobs.last().map_or(0, |job| job.end) {
            return Err(invalid());
        }
        let end = previous + group.frames.len();
        for (index, pixels) in group.frames.iter().chain(group.following).enumerate() {
            self.remember(previous + 1 + index, pixels)?;
        }
        if let Some(filter) = group.filter_following {
            self.remember(end + 1, filter)?;
        }
        self.jobs.push(Job {
            metadata: ReorderedGroup { frames: &[], following: &[], filter_following: None, previous_luma: None, ..group },
            end, following: group.following.len(), filter: group.filter_following.is_some(),
            previous_luma: group.previous_luma.map(<[u8]>::len),
        });
        Ok(())
    }

    pub(super) fn run(self, settings: VideoSettings, parameters: &[u8], step: i32) -> Result<(), EncodeError> {
        let (encoder, key) = self.seed.as_ref().ok_or_else(invalid)?;
        if self.jobs.is_empty() || self.choices.iter().any(|trial| trial.plan.len() != self.jobs.len()) {
            return Err(invalid());
        }
        let writer = WriteMovie { settings, parameters, step, key };
        let choices = self.choices.iter().map(|choice| MovieChoice {
            choice, prefix: Vec::with_capacity(self.jobs.len()),
        }).collect();
        self.branch(0, encoder, &writer, choices)
    }

    fn branch(
        &self, depth: usize, encoder: &VideoPictures, writer: &WriteMovie<'_>, choices: Vec<MovieChoice<'_>>,
    ) -> Result<(), EncodeError> {
        let Some(job) = self.jobs.get(depth) else {
            if encoder.configuration() != writer.parameters {
                return Err(EncodeError::Y4m("group branch changed the decoder configuration"));
            }
            for choice in choices {
                writer.write(&self.directory.join(format!("{}.mp4", choice.choice.name)), &choice.prefix)?;
            }
            return Ok(());
        };
        let mut children = BTreeMap::<GroupQuantization, Vec<MovieChoice<'_>>>::new();
        for choice in choices {
            children.entry(choice.choice.plan[depth]).or_default().push(choice);
        }
        let previous = usize::from(job.metadata.previous_poc);
        let pixels = |index: usize| self.frames[&index].as_ref();
        let frames = (previous + 1..=job.end).map(pixels).collect::<Vec<_>>();
        let following = (job.end + 1..=job.end + job.following).map(pixels).collect::<Vec<_>>();
        let filter_following = job.filter.then(|| pixels(job.end + 1));
        let previous_luma = job.previous_luma.map(|length| &pixels(previous)[..length]);
        let mut continuations: Vec<(VideoPictures, Vec<MovieChoice<'_>>)> = Vec::new();
        for (group_quantization, mut shared) in children {
            let start = std::time::Instant::now();
            let mut next = encoder.fork_reordered()?;
            let group = ReorderedGroup {
                frames: &frames, following: &following, filter_following, previous_luma, group_quantization,
                ..job.metadata
            };
            let samples = next.encode_reordered_group(group)?;
            let elapsed = start.elapsed().as_micros();
            next.release_group_scratch();
            let bytes = samples.iter().map(|(_, payload)| payload.len()).sum::<usize>();
            eprintln!("GROUP_TRIAL\t{depth}\t{previous}\t{}\t{}\t{elapsed}\t{bytes}\t{}",
                job.end, shared.len(), shared.iter().map(|entry| entry.choice.name.as_str()).collect::<Vec<_>>().join(","));
            let samples = Arc::new(samples);
            for entry in &mut shared {
                entry.prefix.push(Arc::clone(&samples));
            }
            if depth + 1 == self.jobs.len() {
                self.branch(depth + 1, &next, writer, shared)?;
            } else if let Some((_, equivalent)) = continuations.iter_mut().find(|(state, _)| state.same_group_handoff(&next)) {
                eprintln!("GROUP_REJOIN\t{depth}\t{}\t{}", job.end, shared.len());
                equivalent.append(&mut shared);
            } else {
                continuations.push((next, shared));
            }
        }
        for (next, shared) in continuations {
            self.branch(depth + 1, &next, writer, shared)?;
        }
        Ok(())
    }
}

struct WriteMovie<'a> {
    settings: VideoSettings,
    parameters: &'a [u8],
    step: i32,
    key: &'a [u8],
}

impl WriteMovie<'_> {
    fn write(&self, path: &Path, sequence: &[Arc<GroupSamples>]) -> Result<(), EncodeError> {
        let mut output = File::create_new(path)?;
        output.write_all(mp4::FILE_TYPE)?;
        output.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")?;
        let mut sizes = vec![u32::try_from(self.key.len()).map_err(|_| EncodeError::ContainerSize)?];
        let mut offsets = vec![0];
        output.write_all(self.key)?;
        for group in sequence {
            for (decode, (display, sample)) in group.iter().enumerate() {
                output.write_all(sample)?;
                sizes.push(u32::try_from(sample.len()).map_err(|_| EncodeError::ContainerSize)?);
                offsets.push((*display as i32 - decode as i32).checked_mul(self.step).ok_or(EncodeError::ContainerSize)?);
            }
        }
        finalize_reordered(output, self.settings, self.parameters, &sizes, &[1], &offsets, None, None)?;
        Ok(())
    }
}
