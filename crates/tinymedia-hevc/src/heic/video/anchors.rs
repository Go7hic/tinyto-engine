use super::*;

#[derive(Clone, Copy)]
pub(in crate::heic) enum SharedPastSearch {
    Lists,
    Reuse,
    Dense,
}

pub(in crate::heic) fn shared_past_search() -> Option<(u8, SharedPastSearch)> {
    crate::scoped_once!(Option<(u8, SharedPastSearch)>, || {
        let setting = crate::preset::tuning_var("R181_SHARED_PAST").ok()?;
        let (span, search) = setting.split_once(',')?;
        let search = match search {
            "lists" => SharedPastSearch::Lists,
            "reuse" => SharedPastSearch::Reuse,
            "dense" => SharedPastSearch::Dense,
            _ => return None,
        };
        Some((span.parse::<u8>().ok()?.clamp(2, 32), search))
    })
}

pub(super) fn opening_compound_qp(distance: u8) -> Option<i8> {
    (&crate::scoped_once!(Option<(u8, i8)>, || {
        let value = crate::preset::tuning_var("R180_OPENING_B").ok()?;
        let (minimum, delta) = value.split_once(',')?;
        Some((minimum.parse::<u8>().ok()?.clamp(2, 32), delta.parse::<i8>().ok()?.clamp(-2, 2)))
    })).filter(|&(minimum, _)| distance >= minimum).map(|(_, delta)| delta)
}

pub(super) fn repeated_anchor_reference(distance: u8) -> bool {
    (&crate::scoped_once!(Option<u8>, || {
        crate::preset::tuning_var("R402_ANCHOR_REPEAT_REF").ok()
            .and_then(|value| value.parse::<u8>().ok())
            .filter(|n| (2..=32).contains(n))
    })).is_some_and(|minimum| distance >= minimum)
}

pub(super) fn long_anchor_as_p(picture: u8) -> bool {
    (&crate::scoped_once!([bool; 256], || {
        let mut selected = [false; 256];
        if let Ok(raw) = crate::preset::tuning_var("R238_P_ANCHORS") {
            if raw == "all" { return [true; 256]; }
            for position in raw.split(',') {
                let position = position.parse::<u8>().expect("P anchor position");
                assert_ne!(position, 0);
                selected[usize::from(position)] = true;
            }
        }
        selected
    }))[usize::from(picture)]
}

pub(super) fn anchor_chroma_step(span: u8) -> [i8; 2] {
    (&crate::scoped_once!(Vec<([u8; 2], [i8; 2])>, || {
        crate::preset::tuning_var("R186_ANCHOR_CHROMA").ok()
            .and_then(|value| value.split(';').map(parse_anchor_chroma_span).collect())
            .unwrap_or_default()
    })).iter().find(|(range, _)| (range[0]..=range[1]).contains(&span))
        .copied()
        .map_or([0; 2], |(_, step)| step)
}

pub(super) fn parse_anchor_chroma_span(value: &str) -> Option<([u8; 2], [i8; 2])> {
    let mut fields = value.split(',');
    let first = fields.next()?.parse::<u8>().ok()?;
    let last = fields.next()?.parse::<u8>().ok()?;
    let cb = fields.next()?.parse::<i8>().ok()?.clamp(-2, 3);
    let cr = fields.next()?.parse::<i8>().ok()?.clamp(-2, 3);
    (fields.next().is_none() && 1 <= first && first <= last && last <= 64)
        .then_some(([first, last], [cb, cr]))
}

pub(super) fn anchor_picture_chroma(poc: u8) -> [i8; 2] {
    (&crate::scoped_once!([[i8; 2]; 256], || {
        let mut offsets = [[0; 2]; 256];
        if let Ok(raw) = crate::preset::tuning_var("R223_ANCHOR_CHROMA") {
            for entry in raw.split(',').filter(|entry| !entry.is_empty()) {
                let fields: [&str; 3] = entry.split(':').collect::<Vec<_>>().try_into()
                    .expect("anchor chroma requires picture, Cb and Cr offsets");
                let picture = NonZeroU8::new(fields[0].parse().unwrap()).unwrap();
                let adjustment = [fields[1], fields[2]].map(|value| value.parse::<i8>().unwrap());
                assert!(adjustment.iter().all(|value| (-4..=4).contains(value)));
                offsets[usize::from(picture.get())] = adjustment;
            }
        }
        offsets
    }))[usize::from(poc)]
}

pub(super) fn terminal_anchor_cr_offset() -> i8 {
    crate::scoped_once!(i8, || crate::preset::tuning_var("R180_TERMINAL_CR").ok()
        .and_then(|value| value.parse::<i8>().ok()).unwrap_or(0).clamp(0, 2))
}

pub(super) fn filter_leaf_luma(past: &[u8], current: &[u8], future: &[u8]) -> Vec<u8> {
    // A rounded [1, 2, 1] average with a one-level gate moves at
    // most one level. A half-level between two output levels rounds up.
    current.iter().zip(past).zip(future).map(|((&y, &before), &after)| {
        let higher = y.saturating_add(1);
        if before == higher && after == higher { higher } else { y }
    }).collect()
}

pub(super) fn exposed_details(current: &[u8], previous: &[u8], [w, h]: [usize; 2], shift: i8) -> bool {
    let rows = usize::from(shift.unsigned_abs());
    let (start, previous_row) = if shift > 0 { (h - rows, h - 1) } else { (0, 0) };
    let mut changed = 0;
    for y in start..start + rows {
        for x in (0..w).step_by(4) {
            changed +=
                usize::from(current[y * w + x].abs_diff(previous[previous_row * w + x]) >= 8);
        }
    }
    changed * 100 >= rows * w.div_ceil(4) * 12
}

pub(super) fn use_static_copies(
    luma: &[u8],
    [width, height]: [usize; 2],
    still: usize,
    copies: &[BlockCopies],
) -> bool {
    let area = width * height;
    still * 4 >= area
        && (still * 16 >= area * 15 || enough_unchanged_detail(luma, [width, height], copies))
}

#[derive(Clone, Copy)]
pub(super) struct CopyInputs<'a> {
    pub(super) current: [&'a [u8]; 3],
    pub(super) previous: [&'a [u8]; 3],
    pub(super) neutral_chroma: bool,
}

pub(super) fn find_scroll_copies(
    input: CopyInputs<'_>,
    [width, height]: [usize; 2],
    shift: i8,
    still: usize,
    retain_overlap: bool,
    copies: &mut [BlockCopies],
) -> bool {
    let size = [width, height];
    let area = width * height;
    let shifted = find_copies(input, size, shift, retain_overlap, copies);
    shifted * 32 >= area
        && (still + shifted) * 10 >= area * 9
        && enough_unchanged_detail(input.current[0], size, copies)
}

pub(super) fn dense_scroll_rows(luma: &[u8], [width, height]: [usize; 2]) -> bool {
    // An odd stride samples both phases of short horizontal patterns.
    let mut samples = 0;
    let mut delta = 0;
    for y in (1..height.saturating_sub(1)).step_by(7) {
        for x in (1..width).step_by(7) {
            let at = y * width + x;
            delta += usize::from(luma[at].abs_diff(luma[at + width]));
            samples += 1;
        }
    }
    samples != 0 && delta >= COLOR_SCROLL_VERTICAL_DETAIL_LIMIT * samples
}

pub(super) fn has_neutral_chroma([_, cb, cr]: [&[u8]; 3]) -> bool {
    [cb, cr].into_iter().all(|plane| {
        let (chunks, tail) = plane.as_chunks::<32>();
        chunks.iter().all(|chunk| *chunk == [128; 32]) && tail.iter().all(|&sample| sample == 128)
    })
}

pub(super) fn similar_scene(planes: [&[u8]; 3], previous: [&[u8]; 3], size: [usize; 2]) -> bool {
    for (component, (current, previous)) in planes.into_iter().zip(previous).enumerate() {
        let [width, height] = size.map(|value| value >> usize::from(component != 0));
        let mut count = 0;
        let mut difference = 0;
        let mut large_changes = 0;
        let mut detail = 0;
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let at = y * width + x;
                let sample = current[at];
                let error = sample.abs_diff(previous[at]);
                count += 1;
                difference += usize::from(error);
                large_changes += usize::from(error > 20);
                if x + 1 < width {
                    detail += usize::from(sample.abs_diff(current[at + 1]));
                }
                if y + 1 < height {
                    detail += usize::from(sample.abs_diff(current[at + width]));
                }
            }
        }
        let tolerance = if component == 0 { 6 } else { 4 };
        if difference > count * tolerance
            || large_changes * 16 > count
            || (component == 0 && detail < count * 3)
        {
            return false;
        }
    }
    true
}

pub(super) fn find_copies(
    CopyInputs {
        current: planes,
        previous,
        neutral_chroma,
    }: CopyInputs<'_>,
    [width, height]: [usize; 2],
    vertical: i8,
    retain_overlap: bool,
    copies: &mut [BlockCopies],
) -> usize {
    let columns = width.div_ceil(CTU);
    let mut matched = 0;
    for y in (0..height).step_by(MIN_CU) {
        let end_y = (y + MIN_CU).min(height);
        let Some(reference_y) = y.checked_add_signed(isize::from(vertical)) else {
            continue;
        };
        if reference_y + end_y - y > height {
            continue;
        }
        for x in (0..width).step_by(MIN_CU) {
            let copy = &mut copies[y / CTU * columns + x / CTU];
            let bit = 1 << cell_shift(x, y);
            let already_still = copy.still & bit != 0;
            // A fully stationary CTU already has the largest possible copy.
            if already_still && (!retain_overlap || copy.still == u16::MAX) {
                continue;
            }
            let end_x = (x + MIN_CU).min(width);
            let same = if end_x - x == MIN_CU && end_y - y == MIN_CU {
                // Most blocks are complete. Fixed row lengths avoid a
                // general slice comparison on every 8-byte or 4-byte row.
                matching_square::<MIN_CU>(planes[0], previous[0], [x, y], reference_y, width)
                    && (neutral_chroma
                        || (1..3).all(|component| {
                            matching_square::<{ MIN_CU / 2 }>(
                                planes[component],
                                previous[component],
                                [x / 2, y / 2],
                                reference_y / 2,
                                width / 2,
                            )
                        }))
            } else {
                (0..if neutral_chroma { 1 } else { 3 }).all(|component| {
                    let shift = usize::from(component != 0);
                    let stride = width >> shift;
                    let column = x >> shift;
                    let length = (end_x - x) >> shift;
                    (0..(end_y - y) >> shift).all(|row| {
                        let a = ((y >> shift) + row) * stride + column;
                        let b = ((reference_y >> shift) + row) * stride + column;
                        planes[component][a..a + length] == previous[component][b..b + length]
                    })
                })
            };
            if same {
                if vertical == 0 {
                    copy.still |= bit;
                } else {
                    copy.shifted |= bit;
                }
                if !already_still {
                    matched += (end_x - x) * (end_y - y);
                }
            }
        }
    }
    matched
}

#[inline]
pub(super) fn matching_square<const N: usize>(
    current: &[u8],
    previous: &[u8],
    [x, y]: [usize; 2],
    reference_y: usize,
    stride: usize,
) -> bool {
    (0..N).all(|row| {
        let a = (y + row) * stride + x;
        let b = (reference_y + row) * stride + x;
        current[a..a + N] == previous[b..b + N]
    })
}

pub(super) fn enough_unchanged_detail(
    luma: &[u8],
    [width, height]: [usize; 2],
    copies: &[BlockCopies],
) -> bool {
    let mut unmatched = 0usize;
    let mut reused = 0usize;
    let mut masks = copies.iter();
    for y in (0..height).step_by(CTU) {
        let end_y = (height - y).min(CTU);
        for x in (0..width).step_by(CTU) {
            let end_x = (width - x).min(CTU);
            let mask = masks.next().unwrap().mask();
            if end_x == CTU && end_y == CTU {
                // Each 8×8 cell samples rows and columns 1 and 5, plus their
                // immediate neighbours. A full CTU needs no edge clamping.
                let mut bits = mask;
                for row in (y..y + CTU).step_by(MIN_CU) {
                    let rows = [1, 2, 5, 6].map(|dy| {
                        let start = (row + dy) * width + x;
                        &luma[start..start + CTU]
                    });
                    let [a, b, c, d] = rows;
                    for k in [0, MIN_CU, 2 * MIN_CU, 3 * MIN_CU] {
                        let detail = 1 + [1, 5]
                            .into_iter()
                            .map(|offset| {
                                let j = k + offset;
                                usize::from(a[j].abs_diff(a[j + 1]))
                                    + usize::from(a[j].abs_diff(b[j]))
                                    + usize::from(c[j].abs_diff(c[j + 1]))
                                    + usize::from(c[j].abs_diff(d[j]))
                            })
                            .sum::<usize>();
                        if bits & 1 != 0 {
                            reused += detail;
                        } else {
                            unmatched += detail;
                        }
                        bits >>= 1;
                    }
                }
            } else {
                for dy in (0..end_y).step_by(MIN_CU) {
                    for dx in (0..end_x).step_by(MIN_CU) {
                        let mut detail = 1usize;
                        for row in (y + dy + 1..(y + dy + MIN_CU).min(height)).step_by(4) {
                            let below = (row + 1).min(height - 1) * width;
                            for col in (x + dx + 1..(x + dx + MIN_CU).min(width)).step_by(4) {
                                let value = luma[row * width + col];
                                detail += usize::from(
                                    value.abs_diff(luma[row * width + (col + 1).min(width - 1)]),
                                );
                                detail += usize::from(value.abs_diff(luma[below + col]));
                            }
                        }
                        if mask & (1 << cell_shift(x + dx, y + dy)) != 0 {
                            reused += detail;
                        } else {
                            unmatched += detail;
                        }
                    }
                }
            }
        }
    }
    debug_assert!(masks.next().is_none());
    7 * reused >= unmatched
}

pub(in crate::heic) fn predicted_header(
    qp: u8,
    sao: bool,
    sao_flags: [bool; 2],
    poc: NonZeroU8,
    use_inter_neighbours: bool,
    deblock_inter: bool,
    references: ReferenceSet,
    slice_chroma: Option<[i8; 2]>,
    b_init: bool,
    b_merge_count: usize,
    deblock_offsets: [i8; 2],
    colocated_list: Option<usize>,
    segment: Option<(usize, u32)>,
) -> Bits {
    let mut slice = predicted_header_prefix(
        qp,
        sao,
        sao_flags,
        poc,
        use_inter_neighbours,
        deblock_inter,
        references,
        slice_chroma,
        b_init,
        b_merge_count,
        deblock_offsets,
        colocated_list,
        segment,
    );
    finish_slice_header(&mut slice, true, None);
    slice
}

pub(in crate::heic) fn predicted_header_prefix(
    qp: u8,
    sao: bool,
    [sao_luma, sao_chroma]: [bool; 2],
    poc: NonZeroU8,
    use_inter_neighbours: bool,
    deblock_inter: bool,
    references: ReferenceSet,
    slice_chroma: Option<[i8; 2]>,
    b_init: bool,
    b_merge_count: usize,
    deblock_offsets: [i8; 2],
    colocated_list: Option<usize>,
    segment: Option<(usize, u32)>,
) -> Bits {
    let mut slice = Bits::default();
    slice.bit(segment.is_none_or(|(address, _)| address == 0));
    let b = matches!(references, ReferenceSet::Between { .. });
    let parameter_set = match references {
        ReferenceSet::Between { retained, .. } => crate::heic::adaptive::b_parameter_set(retained),
        _ => u32::from(use_inter_neighbours),
    };
    slice.unsigned(parameter_set);
    if let Some((address, bits)) = segment.filter(|&(address, _)| address != 0) {
        slice.fixed(bits, address as u64);
    }
    slice.unsigned(if b { 0 } else { 1 });
    slice.fixed(VIDEO_POC_BITS, u64::from(poc.get()));
    match references {
        ReferenceSet::Previous | ReferenceSet::Past(1) => slice.bit(true),
        ReferenceSet::Past(past) => {
            slice.bit(false); // Explicit short-term reference set.
            slice.bit(false); // Do not predict it from the SPS set.
            slice.unsigned(1); // One negative delta.
            slice.unsigned(0); // No positive delta.
            slice.unsigned(u32::from(past - 1));
            slice.bit(true);
        }
        ReferenceSet::TwoPast { recent, older } => {
            slice.bit(false); // Explicit short-term reference set.
            slice.bit(false); // No prediction from the SPS set.
            slice.unsigned(2);
            slice.unsigned(0);
            slice.unsigned(u32::from(recent - 1));
            slice.bit(true);
            slice.unsigned(u32::from(older - recent - 1));
            slice.bit(true);
        }
        ReferenceSet::Between { refs, .. } | ReferenceSet::Pivot { refs } => {
            slice.bit(false);
            slice.bit(false);
            if refs.second_is_past {
                let [recent, older] = refs.distances.map(|list| list[0]);
                let distinct = older != recent;
                let second = distinct.then_some(older).or_else(|| {
                    let retained = refs.distances[0][1];
                    (retained > recent).then_some(retained)
                });
                slice.unsigned(1 + u32::from(second.is_some()));
                slice.unsigned(0);
                slice.unsigned(u32::from(recent - 1));
                slice.bit(true);
                if let Some(second) = second {
                    slice.unsigned(u32::from(second - recent - 1));
                    slice.bit(distinct); // Retained-only pictures stay outside both active lists.
                }
            } else {
                for list in refs.distances {
                    slice.unsigned(list.iter().take_while(|&&poc| poc != 0).count() as u32);
                }
                for (list, active) in refs.distances.into_iter().zip(refs.active) {
                    let mut prior = 0;
                    for (index, distance) in list.into_iter().take_while(|&poc| poc != 0).enumerate() {
                        slice.unsigned(u32::from(distance - prior - 1));
                        slice.bit(index < usize::from(active));
                        prior = distance;
                    }
                }
            }
        }
    }
    if crate::heic::temporal_motion::TemporalMotionPolicy::get().is_some() {
        slice.bit(colocated_list.is_some());
    }
    if sao {
        slice.bit(sao_luma);
        slice.bit(sao_chroma);
    }
    let dual_p = matches!(references, ReferenceSet::TwoPast { .. }
        | ReferenceSet::Pivot { refs: BReferenceSet { active: [1, 1], .. } });
    let b_counts = match references { ReferenceSet::Between { refs, .. } => refs.active, _ => [1; 2] };
    slice.bit(dual_p || b_counts != [1; 2]); // Override the PPS default as needed.
    if dual_p {
        slice.unsigned(1); // num_ref_idx_l0_active_minus1.
    } else if b_counts != [1; 2] {
        for count in b_counts {
            slice.unsigned(u32::from(count - 1));
        }
    }
    if let ReferenceSet::Between { refs, weight, .. } = references {
        let one_picture = refs.second_is_past && refs.distances[0][0] == refs.distances[1][0];
        if low_delay_anchor_settings().is_some() && !one_picture {
            slice.bit(false); // L0 uses the default list.
            slice.bit(refs.second_is_past);
            if refs.second_is_past {
                slice.bit(true); // First L1 entry uses the older picture.
                if refs.active[1] == 2 {
                    slice.bit(false); // The second entry uses the newer picture.
                }
            }
        }
        slice.bit(false); // Do not infer zero L1 MVD.
        slice.bit(!b_init); // A B slice can select the P initialization table.
        if let Some(list) = colocated_list {
            slice.bit(list == 0);
            if b_counts[list] > 1 {
                slice.unsigned(0); // The first reference on the chosen list.
            }
        }
        slice.unsigned(3); // Luma weight denominator.
        slice.signed(0); // Equal luma and chroma denominators.
        for (w, count) in [weight, 16 - weight].into_iter().zip(b_counts) {
            for _ in 0..count { slice.bit(w != 8); }
            for _ in 0..count { slice.bit(false); } // Equal weights on both chroma planes.
            if w != 8 {
                for _ in 0..count {
                    slice.signed(i32::from(w) - 8);
                    slice.signed(0); // No luma offset.
                }
            }
        }
    }
    let merge_limit = match references {
        ReferenceSet::Between { .. } => b_merge_count,
        ReferenceSet::Past(_) | ReferenceSet::TwoPast { .. } | ReferenceSet::Pivot { .. }
            if use_inter_neighbours => p_merge_limit(),
        _ => 1,
    };
    slice.unsigned((5 - merge_limit) as u32); // five_minus_max_num_merge_cand.
    slice.signed(i32::from(qp) - 26);
    let p_slice_chroma = parameter_set == 1 && short_p_chroma_offsets().is_some();
    if let Some([cb, cr]) = slice_chroma.or(p_slice_chroma.then_some([0; 2])) {
        debug_assert!(b || p_slice_chroma);
        slice.signed(i32::from(cb));
        slice.signed(i32::from(cr));
    }
    let override_deblock = !deblock_inter || deblock_offsets != [0; 2];
    slice.bit(override_deblock);
    if override_deblock {
        slice.bit(!deblock_inter);
        if deblock_inter {
            for value in deblock_offsets {
                slice.signed(i32::from(value));
            }
        }
    }
    slice
}

/// The longest anchor interval whose B hierarchy (`decoded_picture_slots`) fits the decoded
/// pictures HEVC level 4.1 allows for pictures of `luma_samples`.
pub(crate) fn longest_reordered_interval(luma_samples: usize) -> u8 {
    interval_for_history(luma_samples, older_anchor_policy())
}

pub(super) fn interval_for_history(luma_samples: usize, history: OlderAnchor) -> u8 {
    let depth = level_picture_slots(luma_samples) - 3 - u32::from(history == OlderAnchor::Full);
    1 << depth.min(6)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OlderAnchor {
    Off,
    AnchorOnly,
    Full,
}

pub(super) fn older_anchor_policy() -> OlderAnchor {
    crate::scoped_once!(OlderAnchor, || match crate::preset::tuning_var("R117_REFERENCES").as_deref() {
        Ok("1") => OlderAnchor::Full,
        Ok("anchor") => OlderAnchor::AnchorOnly,
        _ => OlderAnchor::Off,
    })
}

#[derive(Clone, Copy)]
pub(in crate::heic) struct LowDelayAnchor {
    pub(super) minimum_span: u8,
    pub(super) maximum_span: u8,
    pub(super) qp_delta: i8,
    pub(super) long_qp: Option<(u8, i8)>,
    pub history: bool,
}

impl LowDelayAnchor {
    pub(super) fn qp_delta(self, span: u8) -> i8 {
        self.long_qp.filter(|&(minimum, _)| span >= minimum)
            .map_or(self.qp_delta, |(_, delta)| delta)
    }
}

pub(in crate::heic) fn low_delay_anchor_settings() -> Option<LowDelayAnchor> {
    crate::scoped_once!(Option<LowDelayAnchor>, || {
        let value = crate::preset::tuning_var("R168_B_ANCHOR").ok()?;
        let mut fields = value.split(',');
        let minimum_span = fields.next()?.parse::<u8>().ok()?.clamp(1, 32);
        let maximum_span = fields.next()?.parse::<u8>().ok()?.clamp(minimum_span, 64);
        let qp_delta = fields.next()?.parse::<i8>().ok()?.clamp(-4, 4);
        let history = fields.next() == Some("history");
        let long_qp = crate::preset::tuning_var("R171_LONG_ANCHOR_QP").ok().and_then(|range| {
            let (minimum, delta) = range.split_once(',')?;
            let minimum = minimum.parse::<u8>().ok()?.clamp(1, 32);
            let delta = delta.parse::<i8>().ok()?.clamp(-4, 4);
            Some((minimum, delta))
        });
        Some(LowDelayAnchor { minimum_span, maximum_span, qp_delta, long_qp, history })
    })
}

pub(super) fn opening_anchor_qp_step(span: u8) -> i8 {
    (&crate::scoped_once!(Option<(u8, i8)>, || {
        let value = crate::preset::tuning_var("R156_OPENING_P_QP").ok()?;
        match value.split_once(',') {
            Some((minimum, step)) => Some((minimum.parse().ok()?, step.parse().ok()?)),
            None => Some((1, value.parse().ok()?)),
        }
    })).filter(|(minimum, _)| span >= *minimum).map_or(0, |(_, step)| step)
}

pub(super) fn planned_short_anchor_qp(span: u8) -> i8 {
    (&crate::scoped_once!(Option<(std::ops::RangeInclusive<u8>, i8)>, || {
        let value = crate::preset::tuning_var("R394_PLANNED_ANCHOR_QP").ok()?;
        let mut fields = value.split(',');
        let min = fields.next()?.parse::<u8>().ok()?;
        let max = fields.next()?.parse::<u8>().ok()?;
        let step = fields.next()?.parse::<i8>().ok()?;
        (min > 1 && min <= max && max <= 32 && (1..=2).contains(&step)
            && fields.next().is_none()).then_some((min..=max, step))
    })).as_ref().filter(|(range, _)| range.contains(&span)).map_or(0, |(_, step)| *step)
}

pub(super) fn anchor_qp_experiment(picture: u8) -> i8 {
    (&crate::scoped_once!([i8; 256], || {
        let mut offsets = [0; 256];
        if let Ok(raw) = crate::preset::tuning_var("R220_ANCHOR_QP") {
            for entry in raw.split(',') {
                let (position, delta) = entry.split_once(':').expect("anchor QP offset");
                let index = usize::from(position.parse::<u8>().unwrap());
                let delta = delta.parse::<i8>().unwrap();
                assert!(index != 0 && (-4..=4).contains(&delta));
                offsets[index] = delta;
            }
        }
        offsets
    }))[usize::from(picture)]
}

pub(super) fn b_reference_mode() -> u8 {
    crate::scoped_once!(u8, || {
        // Mode 1 still permits two predictors per list inside this group.
        // Mode 2 additionally inserts the previous group's older anchor.
        let limit = if older_anchor_policy() == OlderAnchor::AnchorOnly { 1 } else { 2 };
        crate::preset::tuning_var("R118_B_REFERENCES").ok()
            .and_then(|value| value.parse::<u8>().ok()).unwrap_or(0).min(limit)
    })
}

pub(super) fn primary_b_references_only() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R178_PRIMARY_ONLY").as_deref() == Ok("1"))
}

pub(super) fn short_secondary_scope(retained: bool) -> bool {
    (&crate::scoped_once!(Option<bool>, || match crate::preset::tuning_var("R232_SECONDARY_ROLE").as_deref() {
        Ok("retained") => Some(true),
        Ok("disposable") => Some(false),
        _ => None,
    })).is_none_or(|role| role == retained)
}

#[cfg(r292_reference_lists)]
pub(super) fn secondary_reference_mask(name: &str, picture: u8) -> Option<u8> {
    static ANCHOR: OnceLock<[Option<u8>; 256]> = OnceLock::new();
    static INTERIOR: OnceLock<[Option<u8>; 256]> = OnceLock::new();
    let cache = if name == "R292_ANCHOR_SECONDARY" { &ANCHOR } else { &INTERIOR };
    cache.get_or_init(|| {
        let mut masks = [None; 256];
        if let Ok(value) = crate::preset::tuning_var(name) {
            for row in value.split(',').filter(|row| !row.is_empty()) {
                let (positions, mask) = row.split_once('=').expect("B reference mask with picture positions");
                let value = mask.parse::<u8>().expect("B reference list mask");
                assert!(value <= 3);
                if positions == "*" {
                    masks.fill(Some(value));
                } else {
                    for position in positions.split('+') {
                        masks[usize::from(position.parse::<u8>().expect("B reference picture"))] = Some(value);
                    }
                }
            }
        }
        masks
    })[usize::from(picture)]
}

#[cfg(r292_reference_lists)]
pub(super) fn preview_secondary_lists(
    source: &[u8], primary: [&Reference; 2], secondary: [Option<&Reference>; 2],
    size: [usize; 2], stride: usize, retained: bool, weight: u8, poc: u8,
) -> Option<u8> {
    let &(roles, lists, support) = (&crate::scoped_once!(Option<(u8, u8, u32)>, || {
        let value = crate::preset::tuning_var("R292_PREVIEW_SECONDARY").ok()?;
        let mut fields = value.split(',');
        Some((
            fields.next()?.parse::<u8>().ok()? & 3,
            fields.next()?.parse::<u8>().ok()? & 3,
            fields.next()?.parse::<u32>().ok()?.min(1000),
        ))
    })).as_ref()?;
    let eligible = secondary.map(|reference| reference.is_some());
    let role = if retained { 2 } else { 1 };
    if roles & role == 0 || !eligible.iter().enumerate().any(|(i, &present)| present && lists & (1 << i) != 0) {
        return None;
    }
    let source = ProxyPicture::new(source, size[0], size);
    let primary = primary.map(|reference| ProxyPicture::new(reference.luma(), stride, size));
    let secondary = secondary.map(|reference| reference.map(|reference| ProxyPicture::new(reference.luma(), stride, size)));
    let mut wins = [0u32; 2];
    let mut samples = 0;
    for y in (0..source.height).step_by(12) {
        for x in (0..source.width).step_by(12) {
            let x = (x + 4).min(source.width - 1) as i32;
            let y = (y + 4).min(source.height - 1) as i32;
            let block = source.block(x, y);
            let cost = |reference: [u8; 16]| -> u32 {
                block.into_iter().zip(reference).map(|(a, b)| u32::from(a.abs_diff(b))).sum()
            };
            let best = |reference: &ProxyPicture| {
                let mut answer = (u32::MAX, [0; 16]);
                for dy in [0, -2, 2] {
                    for dx in [0, -2, 2] {
                        let prediction = reference.block(x + dx, y + dy);
                        let error = cost(prediction);
                        if error < answer.0 {
                            answer = (error, prediction);
                        }
                    }
                }
                answer
            };
            let blend = |a: [u8; 16], b: [u8; 16]| {
                cost(std::array::from_fn(|i| ((u16::from(a[i]) * u16::from(weight)
                    + u16::from(b[i]) * u16::from(16 - weight) + 8) / 16) as u8))
            };
            let [(left, a), (right, b)] = primary.each_ref().map(best);
            let incumbent = left.min(right).min(blend(a, b));
            for (i, reference) in secondary.iter().enumerate() {
                if let Some(reference) = reference.as_ref().filter(|_| lists & (1 << i) != 0) {
                    let (error, prediction) = best(reference);
                    let paired = if i == 0 { blend(prediction, b) } else { blend(a, prediction) };
                    wins[i] += u32::from(error.min(paired) + 2 < incumbent);
                }
            }
            samples += 1;
        }
    }
    let mut mask = 3;
    for i in 0..2 {
        if eligible[i] && lists & (1 << i) != 0 && wins[i] * 1000 <= samples * support {
            mask &= !(1 << i);
        }
    }
    if crate::preset::tuning_var_os("R292_SECONDARY_TRACE").is_some() {
        eprintln!("R292_SECONDARY\t{poc}\t{samples}\t{}\t{}\t{mask}", wins[0], wins[1]);
    }
    Some(mask)
}

#[derive(Clone, Copy)]
pub(super) struct AnchorQuality {
    pub(super) residual_percent: u32,
    pub(super) unused_delta: i8,
    pub(super) reused_delta: i8,
    pub(super) competing_reference_percent: Option<u32>,
    pub(super) following_count: usize,
}

pub(super) fn anchor_quality() -> Option<AnchorQuality> {
    crate::scoped_once!(Option<AnchorQuality>, || {
        let value = crate::preset::tuning_var("R129_P_REUSE").ok()?;
        let mut fields = value.split(',');
        Some(AnchorQuality {
            residual_percent: fields.next()?.parse::<u32>().ok()?.clamp(5, 150),
            unused_delta: fields.next()?.parse::<i8>().ok()?.clamp(0, 4),
            reused_delta: fields.next()?.parse::<i8>().ok()?.clamp(-3, 1),
            competing_reference_percent: crate::preset::tuning_var("R132_ANCHOR_COMPETITION").ok()
                .and_then(|value| value.parse::<u32>().ok()).map(|percent| percent.clamp(5, 150)),
            following_count: crate::preset::tuning_var("R405_ANCHOR_REUSE_FOLLOWING").ok()
                .and_then(|value| value.parse::<usize>().ok()).unwrap_or(0).min(4),
        })
    })
}

pub(super) fn anchor_detail_step(frames: &[&[u8]], size: [usize; 2]) -> i8 {
    let Some(percent) = crate::scoped_once!(Option<u64>, || {
        crate::preset::tuning_var("R413_ANCHOR_DETAIL_PERCENT").ok()?.parse::<u64>().ok()
            .filter(|percent| (1..=40).contains(percent))
    }) else { return 0; };
    let [.., previous, current] = frames else { return 0; };
    i8::from(detail_increased(previous, current, size, percent))
}

pub(super) fn detail_increased(previous: &[u8], current: &[u8], [width, height]: [usize; 2], percent: u64) -> bool {
    if width < 3 || height < 3 {
        return false;
    }
    let detail = |plane: &[u8], phase: usize| {
        let mut sum = 0u64;
        for y in (1 + phase..height - 1).step_by(4) {
            for x in (1 + phase..width - 1).step_by(4) {
                let p = y * width + x;
                let laplacian = 4 * i32::from(plane[p]) - [p - 1, p + 1, p - width, p + width]
                    .into_iter().map(|index| i32::from(plane[index])).sum::<i32>();
                sum += u64::from(laplacian.unsigned_abs());
            }
        }
        sum
    };
    // A coarse motion grid misses newly visible detail. Require agreement
    // between two disjoint grids of full-resolution second differences.
    [0, 2].into_iter().all(|phase| {
        let before = detail(previous, phase);
        let after = detail(current, phase);
        before != 0 && after * 100 >= before * (100 + percent)
    })
}

#[cfg(test)]
#[test]
fn anchor_detail_change_requires_both_sample_grids() {
    let size = [16, 16];
    let before = std::array::from_fn::<_, 256, _>(|index| if index % 2 == 0 { 90 } else { 110 });
    let after = before.map(|value| if value == 90 { 88 } else { 112 });
    assert!(detail_increased(&before, &after, size, 10));
    assert!(!detail_increased(&before, &before, size, 10));
    let mut phase_only = before;
    for y in (1..16).step_by(4) {
        for x in (1..16).step_by(4) {
            phase_only[y * 16 + x] = 140;
        }
    }
    assert!(!detail_increased(&before, &phase_only, size, 10));
}

pub(super) fn anchor_quality_map(
    frames: &[&[u8]], following: &[&[u8]], [width, height]: [usize; 2],
    past: (&[u8], usize), setting: AnchorQuality,
) -> Option<Vec<i8>> {
    let (&current, earlier) = frames.split_last()?;
    let (&near, _) = earlier.split_last()?;
    let middle = earlier[(earlier.len() - 1) / 2];
    let columns = width.div_ceil(CTU);
    let rows = height.div_ceil(CTU);
    let mut offsets = Vec::with_capacity(columns * rows);
    let directions = [[0, 0], [-4, 0], [4, 0], [0, -4], [0, 4], [-4, -4], [4, -4], [-4, 4], [4, 4]];
    for y in (0..height).step_by(CTU) {
        for x in (0..width).step_by(CTU) {
            let points = std::array::from_fn::<_, 16, _>(|i| {
                [(x + 4 + 8 * (i % 4)).min(width - 1), (y + 4 + 8 * (i / 4)).min(height - 1)]
            });
            let mut targets = [near, middle].into_iter()
                .chain(following.iter().take(setting.following_count).copied());
            let useful = targets.any(|target| {
                let values = points.map(|[px, py]| target[py * width + px]);
                let mean = ((values.iter().map(|&v| u32::from(v)).sum::<u32>() + 8) / 16) as u8;
                let intra = values.iter().map(|&v| u32::from(v.abs_diff(mean))).sum::<u32>();
                let limit = 8 + intra * setting.residual_percent / 100;
                let sad = |[dx, dy]: [isize; 2], plane: &[u8], stride: usize, limit: u32| {
                    points.iter().zip(values).try_fold(0u32, |error, (&[px, py], value)| {
                        let rx = px.saturating_add_signed(dx).min(width - 1);
                        let ry = py.saturating_add_signed(dy).min(height - 1);
                        let error = error + u32::from(plane[ry * stride + rx].abs_diff(value));
                        (error <= limit).then_some(error)
                    })
                };
                let Some(percent) = setting.competing_reference_percent else {
                    return directions.iter().any(|&offset| sad(offset, current, width, limit).is_some());
                };
                // Preserve the predicted reference wherever the past picture
                // cannot take its place at comparable error on this grid.
                let best = directions.iter().fold(u32::MAX, |best, &offset| {
                    sad(offset, current, width, best).unwrap_or(best)
                });
                if best <= limit { return true; }
                let threshold = best * percent / 100;
                !directions.iter().any(|&offset| sad(offset, past.0, past.1, threshold).is_some())
            });
            offsets.push(if useful { setting.reused_delta } else { setting.unused_delta });
        }
    }
    Some(offsets)
}

pub(super) fn branch_carry_level() -> u8 {
    #[cfg(r306_branch_carry)]
    {
        crate::scoped_once!(u8, || match crate::preset::tuning_var("R306_BRANCH_CARRY").as_deref() {
            Ok("1") => 1,
            Ok("nested") => 2,
            _ => 0,
        })
    }
    #[cfg(not(r306_branch_carry))]
    { 0 }
}

pub(super) fn prefer_handoff_branch() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R322_HANDOFF_FIRST").as_deref() != Ok("0"))
}

pub(super) fn branch_carry_capacity(reorder_depth: u8) -> usize {
    if branch_carry_level() == 0 {
        return 0;
    }
    (usize::from(reorder_depth) + 2).min(MAX_B_ANCESTORS)
}

pub(super) fn b_range_height(from: usize, to: usize, plan: Option<&BHierarchyPlan>) -> usize {
    if to - from < 2 {
        return 0;
    }
    let split = from + selected_b_midpoint(from, to, plan);
    1 + b_range_height(from, split, plan).max(b_range_height(split, to, plan))
}

pub(super) fn parallel_b_search() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R117_B_PARALLEL").as_deref() == Ok("1"))
}

pub(super) fn carry_trailing_b() -> bool {
    cfg!(r172_carry_b) && crate::scoped_once!(bool, || {
        crate::preset::tuning_var("R172_CARRY_B").as_deref() == Ok("1")
    })
}

pub(super) fn carry_after_anchor(picture: u8) -> bool {
    (&crate::scoped_once!(Option<[bool; 256]>, || {
        let raw = crate::preset::tuning_var("R221_CARRY_AFTER").ok()?;
        let mut selected = [false; 256];
        for entry in raw.split(',') {
            let pic = entry.parse::<u8>().expect("carry anchor picture");
            assert_ne!(pic, 0);
            selected[usize::from(pic)] = true;
        }
        Some(selected)
    })).as_ref().is_none_or(|positions| positions[usize::from(picture)])
}

pub(super) fn carry_final_leaf(anchor: u8) -> bool {
    (&crate::scoped_once!([bool; 256], || {
        let mut selected = [false; 256];
        if let Ok(raw) = crate::preset::tuning_var("R222_CARRY_LEAF_AFTER") {
            for entry in raw.split(',').filter(|value| !value.is_empty()) {
                let position = entry.parse::<u8>().expect("leaf carry anchor picture");
                assert_ne!(position, 0);
                selected[usize::from(position)] = true;
            }
        }
        selected
    }))[usize::from(anchor)]
}

pub(super) fn carry_b_midpoint(anchor: u8) -> bool {
    (&crate::scoped_once!([bool; 256], || {
        let mut selected = [false; 256];
        if let Ok(raw) = crate::preset::tuning_var("R240_CARRY_MIDPOINT") {
            for entry in raw.split(',') {
                let picture = entry.parse::<u8>().expect("midpoint carry anchor picture");
                assert_ne!(picture, 0);
                selected[usize::from(picture)] = true;
            }
        }
        selected
    }))[usize::from(anchor)]
}

pub(super) fn carried_leaf_repair() -> Option<(u8, BRepairRegions)> {
    crate::scoped_once!(Option<(u8, BRepairRegions)>, || {
        let setting = crate::preset::tuning_var("R221_CARRIED_LEAF_REPAIR").ok()?;
        let (age, rest) = setting.split_once(',')?;
        Some((age.parse::<u8>().ok()?.clamp(1, 16), BRepairRegions::parse(rest)?))
    })
}

pub(super) fn carry_b_repair() -> Option<(u32, BRepairRegions)> {
    if !carry_trailing_b() {
        return None;
    }
    crate::scoped_once!(Option<(u32, BRepairRegions)>, || {
        let value = crate::preset::tuning_var("R172_CARRY_REPAIR").ok()?;
        let (margin, regions) = value.split_once(',')?;
        Some((margin.parse::<u32>().ok()?.clamp(1, 1000), BRepairRegions::parse(regions)?))
    })
}

#[cfg(r352_anchor_weight)]
pub(super) fn low_delay_luma_weight(poc: u8, recent: &Reference, older: &Reference, source: &[u8],
                         size: [usize; 2], stride: usize) -> u8 {
    #[derive(Clone)]
    enum Weight {
        Equal,
        Colocated,
        Schedule(Box<[u8; 256]>),
    }
    match (&crate::scoped_once!(Weight, || {
        let Ok(setting) = crate::preset::tuning_var("R352_ANCHOR_WEIGHT") else { return Weight::Equal; };
        if setting == "auto" {
            return Weight::Colocated;
        }
        let mut weights = Box::new([8; 256]);
        for entry in setting.split(',') {
            let (poc, weight) = entry.split_once(':').expect("picture and luma weight");
            let poc = poc.parse::<u8>().expect("anchor picture number");
            weights[usize::from(poc)] = weight.parse::<u8>().expect("anchor weight").clamp(1, 15);
        }
        Weight::Schedule(weights)
    })) {
        Weight::Equal => 8,
        Weight::Colocated => Reference::select_weight(recent, older, source, size, stride),
        Weight::Schedule(weights) => weights[usize::from(poc)],
    }
}

pub(super) fn long_b_weight(span: u8) -> Option<u8> {
    (&crate::scoped_once!(Option<(u8, u8)>, || {
        let text = crate::preset::tuning_var("R167_B_WEIGHT").ok()?;
        let (minimum, weight) = text.split_once(',')?;
        Some((minimum.parse::<u8>().ok()?.max(3), weight.parse::<u8>().ok()?.clamp(1, 15)))
    })).filter(|(minimum, _)| span >= *minimum).map(|(_, weight)| weight)
}

pub(super) fn b_parallelism() -> BParallelism<'static> {
    crate::scoped_once!(BParallelism<'static>, || {
        if let Some(workers) = crate::preset::tuning_var("R147_WORKERS").ok().and_then(|s| s.parse::<u8>().ok()) {
            return BParallelism::Workers(workers.clamp(1,8));
        }
        BParallelism::Depth(crate::preset::tuning_var("R119_B_PARALLEL_DEPTH").ok()
            .and_then(|value| value.parse::<u8>().ok()).unwrap_or(1).clamp(1,2))
    })
}

pub(super) fn b_retained_adjustment(distance: u8) -> i8 {
    (&crate::scoped_once!([i8; 2], || {
        ["R119_B_ROOT_SHIFT", "R119_B_MID_SHIFT"].map(|name| crate::preset::tuning_var(name).ok()
            .and_then(|value| value.parse::<i8>().ok()).unwrap_or(0).clamp(-4, 4))
    }))[usize::from(distance <= 4)]
}

#[derive(Clone, Copy)]
pub(super) struct SkipContexts {
    pub(super) split: Context,
    pub(super) skip: [Context; 3],
}

impl SkipContexts {
    pub(super) fn tree(
        &mut self,
        cabac: &mut Cabac<'_>,
        [width, height]: [usize; 2],
        x: usize,
        y: usize,
        side: usize,
    ) {
        if x + side > width || y + side > height {
            // The decoder infers splits at the coded picture boundary.
            let half = side / 2;
            for (dx, dy) in CHILDREN {
                let (x, y) = (x + dx * half, y + dy * half);
                if x < width && y < height {
                    self.tree(cabac, [width, height], x, y, half);
                }
            }
            return;
        }
        if side > MIN_CU {
            // A left or upper neighbour can be at this depth or larger.
            cabac.bin(&mut self.split, false);
        }
        // Available neighbours all skip with the sole zero-motion reference.
        let neighbours = usize::from(x != 0) + usize::from(y != 0);
        cabac.bin(&mut self.skip[neighbours], true);
    }
}

#[derive(Clone, Copy)]
pub(super) struct BPicturePosition {
    pub(super) poc: u8,
    pub(super) quantizer_span: u8,
    pub(super) retained: bool,
    pub(super) carried: bool,
}

pub(super) struct BPictureQuantization {
    pub(super) nominal: u8,
    pub(super) before_texture: u8,
    pub(super) target: u8,
    #[cfg(r372_leaf_texture)]
    pub(super) chroma: [i8; 2],
}

pub(super) fn b_pyramid_qp_offsets() -> Option<[i8; 4]> {
    crate::scoped_once!(Option<[i8; 4]>, || {
        let raw = crate::preset::tuning_var("R498_B_PYRAMID_QP").ok()?;
        let mut fields = raw.split(',');
        let d1 = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        let d2 = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        let d3 = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        let leaf = fields.next()?.parse::<i8>().ok()?.clamp(-4, 8);
        Some([d1, d2, d3, leaf])
    })
}

pub(super) fn b_picture_quantization(
    group: BGroupQuantization,
    BPicturePosition { poc, quantizer_span, retained, carried }: BPicturePosition,
    source: &[u8],
    size: [usize; 2],
    leaf_features: impl FnOnce() -> Option<[u32; 18]>,
) -> BPictureQuantization {
    let (nominal_qp, middle_qp) = if let Some(pyr) = b_pyramid_qp_offsets() {
        let base_qp = group.for_pyramid(retained || carried);
        let step = if quantizer_span >= 9 {
            pyr[0]
        } else if quantizer_span >= 5 {
            pyr[1]
        } else if quantizer_span >= 3 {
            pyr[2]
        } else {
            pyr[3]
        };
        let target = base_qp.saturating_add_signed(step).min(51);
        (target, target)
    } else {
        let qp = group.for_picture(retained || carried);
        let internal_delta = crate::preset::tuning_var("R108_INTERNAL").ok().and_then(|s|s.parse::<i8>().ok()).unwrap_or(-1);
        let quantizer_retained = quantizer_span > 2;
        let internal_qp = if quantizer_retained {
            qp.saturating_add_signed(internal_delta.saturating_add(b_retained_adjustment(quantizer_span))).min(51)
        } else { qp };
        let initial_delta = crate::preset::tuning_var("R108_INITIAL").ok().and_then(|s|s.parse().ok()).unwrap_or(0);
        let middle_qp = if poc <= 2 { internal_qp.saturating_add_signed(initial_delta).min(51) } else { internal_qp };
        let nominal_qp = middle_qp;
        let middle_qp = if !quantizer_retained {
            let (uniform, schedule) = crate::scoped_once!((i8, Vec<i8>), || {
                let uniform = crate::preset::tuning_var("R110_LEAF_QP").ok().and_then(|s|s.parse().ok()).unwrap_or(0);
                let schedule = crate::preset::tuning_var("R110_LEAF_SCHEDULE").unwrap_or_default()
                    .split(',').map(|x|x.parse().unwrap_or(uniform)).collect();
                (uniform,schedule)
            });
            let model = crate::preset::tuning_var("R110_LEAF_MODEL").ok().and_then(|s|s.parse::<i8>().ok()).unwrap_or(0);
            let trace = crate::preset::tuning_var_os("R110_LEAF_TRACE").is_some();
            let default = schedule.get(usize::from(poc)).copied().unwrap_or(uniform);
            let observations = if model != 0 || trace { leaf_features() } else { None };
            let delta = if let Some(feature) = observations {
                if trace {
                    eprintln!("LEAF {poc} {}", feature.map(|x| x.to_string()).join(","));
                }
                if model != 0 { leaf_qp_delta(feature, model) } else { default }
            } else {
                default
            };
            middle_qp.saturating_add_signed(delta).min(51)
        } else { middle_qp };
        (nominal_qp, middle_qp)
    };
    let picture_step = experimental_b_qp(poc).saturating_add(group.group.for_b(retained || carried)[0]);
    #[cfg(r372_leaf_texture)]
    let (texture_step, texture_chroma) = {
        if !retained && !carried && slice_chroma_repair() {
            let texture = || leaf_texture_offsets(source, size);
            #[cfg(r374_leaf_balance)]
            let texture = || {
                let qp = middle_qp.saturating_add_signed(picture_step).min(51);
                balanced_leaf_step(qp)
                    .map(|step| (step, [-step; 2]))
                    .or_else(texture)
            };
            texture().unwrap_or((0, [0; 2]))
        } else {
            (0, [0; 2])
        }
    };
    #[cfg(r372_leaf_texture)]
    let picture_step = picture_step.saturating_add(texture_step);
    #[cfg(r289_wide_motion)]
    let picture_step = if !retained && adaptive::video_coding_side() > CTU {
        picture_step + crate::scoped_once!(i8, || crate::preset::tuning_var("R289_WIDE_LEAF_STEP").ok()
            .and_then(|value| value.parse::<i8>().ok()).unwrap_or(0).clamp(-2, 0))
    } else {
        picture_step
    };
    let target = middle_qp.saturating_add_signed(picture_step).min(51);
    BPictureQuantization {
        nominal: nominal_qp,
        before_texture: middle_qp,
        target,
        #[cfg(r372_leaf_texture)]
        chroma: texture_chroma,
    }
}

pub(super) fn leaf_qp_delta(features:[u32;18], variant:i8) -> i8 {
    let values=crate::preset::tuning_var("R110_LEAF_RULE").unwrap_or_default();
    let mut delta=6i8;
    for test in values.split(';') {
        let Some((left,right))=test.split_once('=') else {continue};
        let Some((feature,threshold))=left.split_once(':') else {continue};
        let (feature, low_y)=feature.strip_prefix("still-").map_or((feature,false),|f|(f,true));
        if low_y && features[0]>=4000 {continue}
        let (feature, below) = feature.strip_prefix("below-").map_or((feature, false), |f| (f, true));
        let Ok(feature)=feature.parse::<usize>() else {continue};
        let Ok(threshold)=threshold.parse::<u32>() else {continue};
        let Ok(maximum)=right.parse::<i8>() else {continue};
        if features.get(feature).is_some_and(|&value| {
            if below { value <= threshold } else { value >= threshold }
        }) {
            delta = delta.min(maximum);
        }
    }
    delta.saturating_add(variant-1).clamp(-2,6)
}

pub(super) fn leaf_budget() -> [u32;5] {
    crate::scoped_once!([u32;5], || {
        let mut config=[0;5];
        for (cell,text) in config.iter_mut().zip(crate::preset::tuning_var("R110_LEAF_BUDGET").unwrap_or_default().split(',')) {
            *cell=text.parse().unwrap_or(0);
        }
        config
    })
}

pub(super) fn leaf_reconstruction_repair() -> Option<(u32, u8, u32)> {
    crate::scoped_once!(Option<(u32, u8, u32)>, || {
        let raw = crate::preset::tuning_var("R120_LEAF_REPAIR").ok()?;
        let mut fields = raw.split(',');
        Some((fields.next()?.parse().ok()?, fields.next()?.parse::<u8>().ok()?.clamp(1, 3),
            fields.next().and_then(|value| value.parse().ok()).unwrap_or(0)))
    })
}

#[derive(Clone, Copy)]
pub(super) struct LeafPreviewSettings {
    pub(super) sample_step: usize,
    pub(super) thresholds: Option<(u32, u32)>,
    pub(super) one_pass: bool,
}

#[cfg(all(r372_leaf_texture, r374_leaf_balance))]
pub(super) fn balanced_leaf_step(qp: u8) -> Option<i8> {
    let preferred = (crate::scoped_once!(Option<u8>, || {
        crate::preset::tuning_var("R374_LEAF_BALANCE").ok()?
            .parse::<u8>().ok().filter(|&step| (1..=2).contains(&step))
    }))?;
    let step = preferred.min(51 - qp);
    // Only coarsen when the existing one-pass preview can request finer
    // luma again. Keep both slice chroma QPs at the starting precision.
    (step != 0 && leaf_reconstruction_repair().is_some()
        && leaf_preview_settings().is_some_and(|settings| settings.one_pass))
        .then_some(step as i8)
}

pub(super) fn leaf_preview_settings() -> Option<LeafPreviewSettings> {
    crate::scoped_once!(Option<LeafPreviewSettings>, || {
        let raw = crate::preset::tuning_var("R121_LEAF_PREVIEW").ok()?;
        let mut fields = raw.split(',');
        let sample_step = fields.next()?.parse::<usize>().ok()?.clamp(2, 64);
        let thresholds: Option<(u32, u32)> = fields.next().and_then(|value| value.parse().ok())
            .zip(fields.next().and_then(|value| value.parse().ok()));
        let one_pass = thresholds.is_some() && fields.next() == Some("once");
        Some(LeafPreviewSettings { sample_step, thresholds, one_pass })
    })
}

pub(super) fn extra_cr_repair(span: u8) -> Option<(u32, u8)> {
    let (low, high, limit, step) = (crate::scoped_once!(Option<(u8, u8, u32, u8)>, || {
        let input = crate::preset::tuning_var("R185_CR_REPAIR").ok()?;
        let mut fields = input.split(',');
        let low = fields.next()?.parse().ok()?;
        let high = fields.next()?.parse().ok()?;
        let limit = fields.next()?.parse::<u32>().ok()?.clamp(1, 1500);
        let step = fields.next()?.parse::<u8>().ok()?.clamp(1, 2);
        (fields.next().is_none() && 3 <= low && low <= high && high <= 32)
            .then_some((low, high, limit, step))
    }))?;
    (low..=high).contains(&span).then_some((limit, step))
}

pub(super) fn chroma_preview_limits(retained: bool, distance: u8) -> Option<([u32; 2], u8)> {
    #[derive(Clone, Copy)]
    struct ChromaPreview {
        limits: [u32; 2],
        step: u8,
        minimum_distance: u8,
    }
    (&crate::scoped_once!([Option<ChromaPreview>; 2], || ["R131_CHROMA_REPAIR", "R143_RETAINED_CHROMA"].map(|key| {
        let raw = crate::preset::tuning_var(key).ok()?;
        let mut fields = raw.split(',');
        let limits = [fields.next()?.parse().ok()?, fields.next()?.parse().ok()?];
        let step = fields.next().and_then(|field| field.parse::<u8>().ok()).unwrap_or(1).clamp(1, 2);
        let minimum_distance = fields.next().and_then(|field| field.parse().ok()).unwrap_or(0);
        (limits != [0; 2]).then_some(ChromaPreview { limits, step, minimum_distance })
    })))[usize::from(retained)].as_ref()
        .filter(|plan| distance >= plan.minimum_distance)
        .map(|plan| (plan.limits, plan.step))
}

pub(super) fn b_picture_chroma_adjustment(poc: u8, retained: bool) -> [i8; 2] {
    (&crate::scoped_once!([[[i8; 2]; 256]; 2], || ["R210_LEAF_CHROMA", "R256_RETAINED_CHROMA"].map(|key| {
        // The disposable-picture offset adds at most two steps before the
        // slice header is written. Permit a wider search inside that range.
        let wide = cfg!(r351_leaf_chroma_offers) && key == "R210_LEAF_CHROMA"
            && crate::preset::tuning_var("R351_LEAF_CHROMA_WIDE").as_deref() == Ok("1");
        let limit = if wide { 10 } else { 4 };
        let mut offsets = [[0; 2]; 256];
        if let Ok(schedule) = crate::preset::tuning_var(key) {
            for entry in schedule.split(',') {
                let mut values = entry.split(':');
                let picture = values.next().and_then(|value| value.parse::<u8>().ok());
                let cb = values.next().and_then(|value| value.parse::<i8>().ok());
                let cr = values.next().and_then(|value| value.parse::<i8>().ok());
                if let (Some(picture), Some(cb), Some(cr), None) = (picture, cb, cr, values.next()) {
                    offsets[usize::from(picture)] = [cb.clamp(-4, limit), cr.clamp(-4, limit)];
                }
            }
        }
        offsets
    })))[usize::from(retained)][usize::from(poc)]
}

pub(super) fn slice_chroma_repair() -> bool {
    crate::scoped_once!(bool, || crate::preset::tuning_var("R131_CHROMA_ONLY").as_deref() == Ok("1"))
}

pub(in crate::heic) fn short_p_chroma_offsets() -> Option<[i8; 2]> {
    crate::scoped_once!(Option<[i8; 2]>, || {
        let value = crate::preset::tuning_var("R165_SHORT_P_CHROMA").ok()?;
        let (cb, cr) = value.split_once(',')?;
        let offsets = [cb, cr].map(|text| text.parse::<i8>().ok().map(|step| -step.clamp(0, 2)));
        let offsets = [offsets[0]?, offsets[1]?];
        (offsets != [0; 2]).then_some(offsets)
    })
}

pub(super) fn opening_leaf_cr_groups() -> u8 {
    crate::scoped_once!(u8, || {
        crate::preset::tuning_var("R383_KEEP_OPENING_LEAF_CR").ok()
            .and_then(|value| value.parse::<u8>().ok())
            .filter(|&groups| groups <= 2)
            .unwrap_or(0)
    })
}

pub(super) fn retained_chroma_offsets(span: u8) -> [i8; 2] {
    (&crate::scoped_once!(Option<(u8, [i8; 2])>, || {
        let setting = crate::preset::tuning_var("R404_RETAINED_CHROMA").ok()?;
        let mut fields = setting.split(',');
        let maximum_span = fields.next()?.parse::<u8>().ok()?;
        let cb = fields.next()?.parse::<i8>().ok()?.clamp(-4, 4);
        let cr = fields.next()?.parse::<i8>().ok()?.clamp(-4, 4);
        (fields.next().is_none() && (3..=32).contains(&maximum_span))
            .then_some((maximum_span, [cb, cr]))
    })).filter(|(maximum, _)| span <= *maximum).map_or([0; 2], |(_, offsets)| offsets)
}

pub(super) fn disposable_chroma_offsets() -> [i8; 2] {
    crate::scoped_once!([i8; 2], || {
        let read = || {
            let value = crate::preset::tuning_var("R162_DISPOSABLE_CHROMA").ok()?;
            let (cb, cr) = value.split_once(',')?;
            Some([cb.parse::<i8>().ok()?.clamp(0, 2), cr.parse::<i8>().ok()?.clamp(0, 2)])
        };
        read().unwrap_or_default()
    })
}

pub(super) fn retained_preview_settings() -> Option<(LeafPreviewSettings, u8)> {
    crate::scoped_once!(Option<(LeafPreviewSettings, u8)>, || {
        let raw = crate::preset::tuning_var("R130_RETAINED_PREVIEW").ok()?;
        let mut fields = raw.split(',');
        let sample_step = fields.next()?.parse::<usize>().ok()?.clamp(2, 64);
        let thresholds = (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?);
        let step = fields.next().and_then(|value| value.parse::<u8>().ok()).unwrap_or(1).clamp(1, 2);
        Some((LeafPreviewSettings { sample_step, thresholds: Some(thresholds), one_pass: true }, step))
    })
}

#[cfg(r366_retained_budget)]
pub(super) fn retained_coarse_limits() -> Option<[u32; 2]> {
    crate::scoped_once!(Option<[u32; 2]>, || {
        let setting = crate::preset::tuning_var("R366_RETAINED_COARSEN").ok()?;
        let (error, loss) = setting.split_once(',')?;
        let limits = [error.parse::<u32>().ok()?, loss.parse::<u32>().ok()?];
        (limits[0] != 0 && limits[1] != 0).then_some(limits)
    })
}

pub(super) fn retained_preview_minimum_span() -> u8 {
    crate::scoped_once!(u8, || crate::preset::tuning_var("R159_RETAINED_PREVIEW_SPAN").ok()
        .and_then(|value| value.parse::<u8>().ok()).unwrap_or(12).clamp(3, 32))
}
