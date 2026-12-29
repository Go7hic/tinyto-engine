//! Fast 2-byte bucket B*-type induced sorting (DivSufSort-hybrid) for BWT construction,
//! with bit-packed linear-time SA-IS fallback for small inputs and tied B* substrings.

const UNPLACED: u32 = u32::MAX;

/// Computes the BWT last column and origin row for a string `rot` already rotated
/// to its lexicographically minimum rotation, where `original` is the offset of the
/// original unrotated string inside `rot`.
pub(super) fn bwt_rotated(rot: &[u8], original: usize) -> (Vec<u8>, usize) {
    let n = rot.len();
    if n == 1 {
        return (vec![rot[0]], 0);
    }
    if n < 2048 {
        return bwt_rotated_small(rot, original);
    }

    let mut a_count = [0u32; 256];
    let mut b_end = vec![0u32; 65536];
    let mut bstar_end = vec![0u32; 65536];
    let mut bstar_pos = Vec::with_capacity(n / 3 + 2);

    // Pass 1: Backward scan classifying A, B, and B* suffixes.
    let mut c1 = rot[n - 1];
    a_count[usize::from(c1)] += 1;
    let mut prev_is_b = false;
    for i in (0..n - 1).rev() {
        let c0 = rot[i];
        if c0 < c1 {
            let bi = (usize::from(c0) << 8) | usize::from(c1);
            b_end[bi] += 1;
            if !prev_is_b {
                bstar_end[bi] += 1;
                bstar_pos.push(i as u32);
            }
            prev_is_b = true;
        } else if c0 > c1 {
            a_count[usize::from(c0)] += 1;
            prev_is_b = false;
        } else if prev_is_b {
            let bi = (usize::from(c0) << 8) | usize::from(c0);
            b_end[bi] += 1;
        } else {
            a_count[usize::from(c0)] += 1;
        }
        c1 = c0;
    }

    bstar_pos.reverse();
    let m = bstar_pos.len();
    bstar_pos.push(n as u32);

    // Compute bucket boundaries in SA[0..n] in place.
    let mut bucket_start = [0u32; 256];
    let mut a_end = [0u32; 256];
    let mut bucket_end = [0u32; 256];

    let mut pos = 0u32;
    for c0 in 0..256usize {
        bucket_start[c0] = pos;
        pos += a_count[c0];
        a_end[c0] = pos;
        let row_base = c0 << 8;
        for c1 in c0..256usize {
            let bi = row_base | c1;
            pos += b_end[bi];
            b_end[bi] = pos;
        }
        bucket_end[c0] = pos;
    }

    let mut sa = vec![0u32; n];

    // Pass 2 & 3: Sort B* suffixes using 2-byte bucketing + substring sort (+ SA-IS if ties).
    if m > 0 {
        let mut bstar_total = 0u32;
        for c0 in 0..255usize {
            let row_base = c0 << 8;
            for c1 in c0 + 1..256usize {
                let bi = row_base | c1;
                let cnt = bstar_end[bi];
                bstar_end[bi] = bstar_total;
                bstar_total += cnt;
            }
        }

        for idx in 0..m {
            let p = bstar_pos[idx] as usize;
            let bi = (usize::from(rot[p]) << 8) | usize::from(rot[p + 1]);
            let slot = &mut bstar_end[bi];
            sa[*slot as usize] = idx as u32;
            *slot += 1;
        }

        let mut names = vec![0u32; m];
        let mut name = 0u32;
        let mut unique = true;
        let mut prev_end = 0usize;
        for c0 in 0..255usize {
            let row_base = c0 << 8;
            for c1 in c0 + 1..256usize {
                let end = bstar_end[row_base | c1] as usize;
                let start = prev_end;
                prev_end = end;
                let cnt = end - start;
                if cnt == 0 {
                    continue;
                }
                if cnt == 1 {
                    names[sa[start] as usize] = name;
                    name += 1;
                } else {
                    let bucket = &mut sa[start..end];
                    bucket.sort_unstable_by(|&a, &b| {
                        let pa = bstar_pos[a as usize] as usize;
                        let ea = (bstar_pos[a as usize + 1] as usize + 2).min(n);
                        let pb = bstar_pos[b as usize] as usize;
                        let eb = (bstar_pos[b as usize + 1] as usize + 2).min(n);
                        rot[pa + 2..ea].cmp(&rot[pb + 2..eb])
                    });
                    let first = bucket[0] as usize;
                    names[first] = name;
                    let mut prev_p = bstar_pos[first] as usize;
                    let mut prev_e = (bstar_pos[first + 1] as usize + 2).min(n);
                    for &idx in &bucket[1..] {
                        let idx = idx as usize;
                        let p = bstar_pos[idx] as usize;
                        let e = (bstar_pos[idx + 1] as usize + 2).min(n);
                        if rot[p + 2..e] != rot[prev_p + 2..prev_e] {
                            name += 1;
                        } else {
                            unique = false;
                        }
                        names[idx] = name;
                        prev_p = p;
                        prev_e = e;
                    }
                    name += 1;
                }
            }
        }

        // Reuse `bstar_end` as write pointers at the front of each B(c0, c1) bucket (c0 < c1).
        for c0 in 0..255usize {
            let row_base = c0 << 8;
            for c1 in c0 + 1..256usize {
                bstar_end[row_base | c1] = b_end[row_base | (c1 - 1)];
            }
        }

        if unique {
            let sorted_indices = sa[..m].to_vec();
            for idx in sorted_indices {
                let p = bstar_pos[idx as usize];
                let pu = p as usize;
                let bi = (usize::from(rot[pu]) << 8) | usize::from(rot[pu + 1]);
                let slot = &mut bstar_end[bi];
                sa[*slot as usize] = p;
                *slot += 1;
            }
        } else {
            for v in &mut names {
                *v += 1;
            }
            names.push(0);
            let reduced = sorted_suffixes_u32(&names, name as usize + 1);
            for idx in reduced.into_iter().skip(1) {
                let p = bstar_pos[idx as usize];
                let pu = p as usize;
                let bi = (usize::from(rot[pu]) << 8) | usize::from(rot[pu + 1]);
                let slot = &mut bstar_end[bi];
                sa[*slot as usize] = p;
                *slot += 1;
            }
        }

        // Pass 4: Induce all non-B* B-type suffixes (right-to-left over B-type slots).
        for c1 in (0..256usize).rev() {
            let start = a_end[c1] as usize;
            let end = bucket_end[c1] as usize;
            let c1_byte = c1 as u8;
            for i in (start..end).rev() {
                let j = sa[i] as usize;
                if j > 0 {
                    let c0 = rot[j - 1];
                    if c0 <= c1_byte {
                        let bi = (usize::from(c0) << 8) | c1;
                        b_end[bi] -= 1;
                        sa[b_end[bi] as usize] = (j - 1) as u32;
                    }
                }
            }
        }
    }

    // Pass 5: Induce all A-type suffixes and emit BWT column in one forward scan.
    let mut a_ptr = bucket_start;
    let last_byte = rot[n - 1];
    let last_char = usize::from(last_byte);
    sa[a_ptr[last_char] as usize] = (n - 1) as u32;
    a_ptr[last_char] += 1;

    let mut column = vec![0u8; n];
    let mut row = 0usize;
    let orig = original as u32;

    for c in 0..256usize {
        let c_byte = c as u8;
        let b_start = bucket_start[c] as usize;
        let mid = a_end[c] as usize;
        let b_end_c = bucket_end[c] as usize;

        for i in b_start..mid {
            let j = sa[i];
            if j == orig {
                row = i;
            }
            if j > 0 {
                let prev = rot[j as usize - 1];
                column[i] = prev;
                if prev >= c_byte {
                    let slot = &mut a_ptr[usize::from(prev)];
                    sa[*slot as usize] = j - 1;
                    *slot += 1;
                }
            } else {
                column[i] = last_byte;
            }
        }

        for i in mid..b_end_c {
            let j = sa[i];
            if j == orig {
                row = i;
            }
            if j > 0 {
                let prev = rot[j as usize - 1];
                column[i] = prev;
                if prev > c_byte {
                    let slot = &mut a_ptr[usize::from(prev)];
                    sa[*slot as usize] = j - 1;
                    *slot += 1;
                }
            } else {
                column[i] = last_byte;
            }
        }
    }

    (column, row)
}

fn bwt_rotated_small(rot: &[u8], original: usize) -> (Vec<u8>, usize) {
    let len = rot.len();
    let mut symbols = Vec::with_capacity(len + 1);
    for &b in rot {
        symbols.push(u32::from(b) + 1);
    }
    symbols.push(0);
    let order = sorted_suffixes_u32(&symbols, 257);
    let mut row = 0;
    let mut column = Vec::with_capacity(len);
    for (at, suffix) in order.into_iter().skip(1).enumerate() {
        let position = suffix as usize;
        if position == original {
            row = at;
        }
        let previous = if position == 0 { len - 1 } else { position - 1 };
        column.push(rot[previous]);
    }
    (column, row)
}

#[inline(always)]
fn get_bit(bits: &[u64], index: usize) -> bool {
    (bits[index >> 6] >> (index & 63)) & 1 != 0
}

#[inline(always)]
fn set_bit(bits: &mut [u64], index: usize) {
    bits[index >> 6] |= 1u64 << (index & 63);
}

#[inline(always)]
fn turn(at: usize, rising: &[u64]) -> bool {
    at != 0 && get_bit(rising, at) && !get_bit(rising, at - 1)
}

fn sorted_suffixes_u32(symbols: &[u32], alphabet: usize) -> Vec<u32> {
    if symbols.len() == 1 {
        return vec![0];
    }
    let len = symbols.len();
    let mut rising = vec![0u64; len.div_ceil(64)];
    set_bit(&mut rising, len - 1);
    let mut counts = vec![0usize; alphabet];
    counts[0] = 1;
    let mut starts = Vec::new();
    let mut next_rising = true;
    for position in (0..len - 1).rev() {
        let here = symbols[position];
        let next = symbols[position + 1];
        counts[here as usize] += 1;
        let is_rising = here < next || (here == next && next_rising);
        if is_rising {
            set_bit(&mut rising, position);
        } else if next_rising {
            starts.push((position + 1) as u32);
        }
        next_rising = is_rising;
    }
    starts.reverse();

    let mut end = 0;
    let buckets: Vec<(usize, usize)> = counts
        .into_iter()
        .map(|count| {
            let start = end;
            end += count;
            (start, end)
        })
        .collect();

    let mut order = vec![UNPLACED; len];
    induce_u32(symbols, &rising, &buckets, &starts, &mut order);

    let mut names = vec![0u32; len.div_ceil(2)];
    let mut previous = None;
    let mut name = 0u32;
    for &suffix in &order {
        if suffix == UNPLACED || !turn(suffix as usize, &rising) {
            continue;
        }
        if let Some(prior) = previous {
            if !same_substring_u32(symbols, &rising, prior, suffix as usize) {
                name += 1;
            }
        }
        names[suffix as usize / 2] = name;
        previous = Some(suffix as usize);
    }
    let count = name as usize + 1;
    for (index, &position) in starts.iter().enumerate() {
        names[index] = names[position as usize / 2];
    }
    names.truncate(starts.len());
    let reduced_order = if count == starts.len() {
        let mut sorted = vec![0u32; count];
        for (position, name) in names.into_iter().enumerate() {
            sorted[name as usize] = position as u32;
        }
        sorted
    } else {
        sorted_suffixes_u32(&names, count)
    };
    let ordered_starts: Vec<u32> = reduced_order
        .into_iter()
        .map(|index| starts[index as usize])
        .collect();
    order.fill(UNPLACED);
    induce_u32(symbols, &rising, &buckets, &ordered_starts, &mut order);
    order
}

fn same_substring_u32(symbols: &[u32], rising: &[u64], left: usize, right: usize) -> bool {
    for offset in 0.. {
        let a = left + offset;
        let b = right + offset;
        if symbols[a] != symbols[b] || get_bit(rising, a) != get_bit(rising, b) {
            return false;
        }
        if offset != 0 {
            let (a_end, b_end) = (turn(a, rising), turn(b, rising));
            if a_end || b_end {
                return a_end && b_end;
            }
        }
    }
    unreachable!()
}

fn induce_u32(
    symbols: &[u32],
    rising: &[u64],
    buckets: &[(usize, usize)],
    turns: &[u32],
    order: &mut [u32],
) {
    let mut ends: Vec<usize> = buckets.iter().map(|&(_, end)| end).collect();
    for &suffix in turns.iter().rev() {
        let slot = &mut ends[symbols[suffix as usize] as usize];
        *slot -= 1;
        order[*slot] = suffix;
    }
    let mut starts: Vec<usize> = buckets.iter().map(|&(start, _)| start).collect();
    for at in 0..order.len() {
        let placed = order[at];
        if placed != UNPLACED && placed != 0 {
            let before = (placed - 1) as usize;
            if !get_bit(rising, before) {
                let slot = &mut starts[symbols[before] as usize];
                order[*slot] = before as u32;
                *slot += 1;
            }
        }
    }
    for (end, &(_, original)) in ends.iter_mut().zip(buckets) {
        *end = original;
    }
    for at in (0..order.len()).rev() {
        let placed = order[at];
        if placed != UNPLACED && placed != 0 {
            let before = (placed - 1) as usize;
            if get_bit(rising, before) {
                let slot = &mut ends[symbols[before] as usize];
                *slot -= 1;
                order[*slot] = before as u32;
            }
        }
    }
}
