use super::*;

#[derive(Clone, Copy)]
pub(crate) struct AnchorIntervals {
    pub(super) spacing: usize,
    pub(super) minimum_span: usize,
    pub(super) anchor_price: u64,
    pub(super) reference_price: u64,
    pub(super) minimum_gain: u64,
    pub(crate) first_delta: i8,
    pub(crate) read_ahead_bytes: usize,
    pub(crate) split_full: bool,
    pub(super) intra_cost: bool,
    pub(super) observe: bool,
}

impl AnchorIntervals {
    pub(crate) fn read() -> Option<Self> {
        let value = crate::preset::tuning_var("R159_ANCHOR_SPLIT").ok()?;
        let mut fields = value.split(',');
        let mut policy = Self {
            spacing: fields.next()?.parse::<usize>().ok()?.clamp(8, 32),
            minimum_span: fields.next()?.parse::<usize>().ok()?.clamp(3, 16),
            anchor_price: fields.next()?.parse::<u64>().ok()?.clamp(80, 300),
            reference_price: fields.next()?.parse::<u64>().ok()?.clamp(80, 200),
            minimum_gain: fields.next()?.parse::<u64>().ok()?.min(100),
            first_delta: fields.next()?.parse::<i8>().ok()?.clamp(-3, 3),
            read_ahead_bytes: 24 * 1024 * 1024,
            split_full: false,
            intra_cost: false,
            observe: false,
        };
        for field in fields {
            match field {
                "observe" => policy.observe = true,
                "intra" => policy.intra_cost = true,
                "full" => policy.split_full = true,
                budget => {
                    policy.read_ahead_bytes = budget.parse::<usize>().ok()?.clamp(1, 24) << 20;
                }
            }
        }
        Some(policy)
    }

    pub(crate) fn can_split_group(self, span: usize) -> bool {
        // A split must fit two minimum spans in strictly fewer than
        // 2 * span pictures, even when the lookahead reaches EOF.
        span > self.minimum_span
    }

    pub(crate) fn prices_intervals(self) -> bool {
        !self.observe || crate::preset::tuning_var_os("R159_ANCHOR_TRACE").is_some()
    }
}

impl HierarchyLookahead<'_> {
    pub(super) fn intra_costs(&self, frame: usize) -> Vec<u32> {
        let picture = &self.pictures[frame];
        self.coordinates
            .iter()
            .zip(&self.patches[frame])
            .map(|(&xy, source)| proxy_intra_price(picture, source, xy))
            .collect()
    }

    pub(super) fn past(&mut self, from: usize, to: usize, older: Option<usize>, intra: Option<&[u32]>) -> u64 {
        let recent = self.prepare(to, from);
        let older = older.map(|reference| self.prepare(to, reference));
        let recent = self.matches[recent].as_ref().unwrap();
        let older = older.and_then(|index| self.matches[index].as_deref());
        recent
            .iter()
            .enumerate()
            .map(|(i, recent)| {
                let best = older.map_or(recent.score, |old| recent.score.min(old[i].score + 2));
                u64::from(intra.map_or(best, |intra| best.min(intra[i])) + 4)
            })
            .sum()
    }

    pub(super) fn branch(&mut self, from: usize, to: usize, weight: u64, memo: &mut [Option<u64>]) -> u64 {
        if to - from < 2 {
            return 0;
        }
        let slot = from * self.pictures.len() + to;
        if let Some(value) = memo[slot] {
            return value;
        }
        let middle = from + hierarchy_midpoint(to - from);
        let value = self.bidirectional(from, middle, to, weight)
            + self.branch(from, middle, weight, memo)
            + self.branch(middle, to, weight, memo);
        memo[slot] = Some(value);
        value
    }
}

impl VideoPictures {
    pub(crate) fn choose_anchor_interval(
        &self,
        frames: &[&[u8]],
        nominal: usize,
        policy: AnchorIntervals,
    ) -> Option<usize> {
        let previous = self.reference.as_ref()?;
        self.choose_anchor_interval_from_luma(previous.luma(), self.padded[0], frames, nominal, policy)
    }

    pub(crate) fn choose_anchor_interval_from_luma(
        &self,
        previous_luma: &[u8],
        previous_stride: usize,
        frames: &[&[u8]],
        nominal: usize,
        policy: AnchorIntervals,
    ) -> Option<usize> {
        let end = frames.len();
        let minimum = policy.minimum_span;
        let full = end == nominal && policy.split_full;
        if (!full && end <= nominal) || end >= 2 * nominal || end < 2 * minimum {
            return None;
        }
        let low = minimum.max(end - nominal);
        let high = nominal.min(end - minimum);
        if low > high {
            return None;
        }
        let pictures = std::iter::once(ProxyPicture::new(
            previous_luma,
            previous_stride,
            self.size,
        ))
        .chain(
            frames
                .iter()
                .map(|frame| ProxyPicture::new(frame, self.size[0], self.size)),
        )
        .collect::<Vec<_>>();
        let mut lookahead = HierarchyLookahead::new(&pictures, policy.spacing);
        let mut branches = vec![None; pictures.len().pow(2)];
        let older = (older_anchor_policy() != OlderAnchor::Off).then_some(0);
        let trace = crate::preset::tuning_var_os("R159_ANCHOR_TRACE").is_some();
        let end_intra = policy.intra_cost.then(|| lookahead.intra_costs(end));
        let mut cost = |split| {
            if split == end {
                let anchor = lookahead.past(0, end, None, end_intra.as_deref());
                let between = lookahead.branch(0, end, policy.reference_price, &mut branches);
                return anchor * policy.anchor_price / 100 + between;
            }
            let split_intra = policy.intra_cost.then(|| lookahead.intra_costs(split));
            let anchors = lookahead.past(0, split, None, split_intra.as_deref())
                + lookahead.past(split, end, older, end_intra.as_deref());
            let between = lookahead.branch(0, split, policy.reference_price, &mut branches)
                + lookahead.branch(split, end, policy.reference_price, &mut branches);
            if trace {
                eprintln!("R159_ANCHOR_PRICE\t{end}\t{split}\t{anchors}\t{between}");
            }
            anchors * policy.anchor_price / 100 + between
        };
        let base = cost(nominal);
        let best = (low..=high)
            .map(|split| (cost(split), nominal - split, split))
            .min()?;
        let accepted = best.2 != nominal && best.0 * 1000 < base * (1000 - policy.minimum_gain);
        if trace {
            eprintln!(
                "R159_ANCHORS\t{end}\t{nominal}\t{}\t{base}\t{}\t{accepted}",
                best.2, best.0,
            );
        }
        (accepted && !policy.observe).then_some(best.2)
    }
}
