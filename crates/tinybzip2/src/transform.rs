use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::{invalid, io};

/// Shared atomic decoded-byte budget for parallel block inflation.
pub(super) struct SharedBudget {
    remaining: AtomicUsize,
    exceeded: AtomicBool,
}

impl SharedBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(limit),
            exceeded: AtomicBool::new(false),
        }
    }

    pub(super) fn is_exceeded(&self) -> bool {
        self.exceeded.load(Ordering::Relaxed)
    }

    /// Reserve up to `want` bytes (at least `min_need` bytes). Returns the granted count or `None`.
    pub(super) fn try_reserve(&self, min_need: usize, want: usize) -> Option<usize> {
        if self.exceeded.load(Ordering::Relaxed) {
            return None;
        }
        let mut cur = self.remaining.load(Ordering::Relaxed);
        loop {
            if cur < min_need {
                self.exceeded.store(true, Ordering::Relaxed);
                return None;
            }
            let take = want.min(cur).max(min_need);
            match self.remaining.compare_exchange_weak(
                cur,
                cur - take,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(take),
                Err(next) => cur = next,
            }
        }
    }

    pub(super) fn release(&self, unused: usize) {
        if unused != 0 && !self.exceeded.load(Ordering::Relaxed) {
            self.remaining.fetch_add(unused, Ordering::Relaxed);
        }
    }
}

pub(super) const SYMBOLS: usize = 258;

pub(super) fn split_blocks(mut input: &[u8], capacity: usize) -> Vec<&[u8]> {
    let mut blocks = Vec::new();
    while !input.is_empty() {
        let mut consumed = 0;
        let mut encoded = 0;
        let max_encoded = capacity - 19;
        while consumed < input.len() && encoded < max_encoded {
            let run = run_length(&input[consumed..]);
            encoded += if run < 4 { run } else { 5 };
            consumed += run;
        }
        let (block, rest) = input.split_at(consumed);
        blocks.push(block);
        input = rest;
    }
    blocks
}

#[inline(always)]
fn run_length(bytes: &[u8]) -> usize {
    let first = bytes[0];
    let max = bytes.len().min(255);
    let mut len = 1;
    while len < max && bytes[len] == first {
        len += 1;
    }
    len
}

pub(super) fn rle(bytes: &[u8]) -> Vec<u8> {
    let mut coded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let len = bytes.len();
    while i < len {
        let b = bytes[i];
        if i + 1 < len && bytes[i + 1] != b {
            coded.push(b);
            i += 1;
            continue;
        }
        let count = run_length(&bytes[i..]);
        if count < 4 {
            coded.extend_from_slice(&bytes[i..i + count]);
        } else {
            coded.extend_from_slice(&[b, b, b, b, (count - 4) as u8]);
        }
        i += count;
    }
    coded
}

/// The minimum rotation makes suffix order agree with rotation order. When
/// one suffix is a prefix of another, its wrapped continuation is the
/// minimum rotation, so it also sorts first among the full rotations.
pub(super) fn bwt(bytes: &[u8]) -> (Vec<u8>, usize) {
    let len = bytes.len();
    if len <= 1 {
        return (bytes.to_vec(), 0);
    }
    let first = minimum_rotation(bytes);
    if first == 0 {
        return super::suffix::bwt_rotated(bytes, 0);
    }
    let mut rotated = Vec::with_capacity(len);
    rotated.extend_from_slice(&bytes[first..]);
    rotated.extend_from_slice(&bytes[..first]);
    super::suffix::bwt_rotated(&rotated, len - first)
}

fn minimum_rotation(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let (mut left, mut right, mut matched) = (0usize, 1usize, 0usize);
    while left < len && right < len && matched < len {
        // Fast path: compare 8 bytes at a time while both cursors are in bounds without wrapping.
        while matched + 8 <= len && left + matched + 8 <= len && right + matched + 8 <= len {
            let x = u64::from_be_bytes(
                bytes[left + matched..left + matched + 8]
                    .try_into()
                    .unwrap(),
            );
            let y = u64::from_be_bytes(
                bytes[right + matched..right + matched + 8]
                    .try_into()
                    .unwrap(),
            );
            if x == y {
                matched += 8;
            } else {
                matched += (x ^ y).leading_zeros() as usize / 8;
                break;
            }
        }
        if matched >= len {
            break;
        }
        let lx = left + matched;
        let rx = right + matched;
        let x = bytes[if lx >= len { lx - len } else { lx }];
        let y = bytes[if rx >= len { rx - len } else { rx }];
        if x == y {
            matched += 1;
            continue;
        }
        if x > y {
            left += matched + 1;
            if left == right {
                left += 1;
            }
        } else {
            right += matched + 1;
            if right == left {
                right += 1;
            }
        }
        matched = 0;
    }
    left.min(right)
}

fn offsets(counts: &mut [u32; 256]) {
    let mut total = 0u32;
    for count in counts.iter_mut() {
        let size = *count;
        *count = total;
        total += size;
    }
}

pub(super) fn alphabet(last: &[u8]) -> Vec<u8> {
    let mut used = [false; 256];
    for &byte in last {
        used[usize::from(byte)] = true;
    }
    used.into_iter()
        .enumerate()
        .filter_map(|(symbol, using)| using.then_some(symbol as u8))
        .collect()
}

pub(super) fn to_tokens(last: &[u8], alphabet: &[u8]) -> Vec<u16> {
    let mut recent = [0u8; 256];
    let alpha_len = alphabet.len();
    recent[..alpha_len].copy_from_slice(alphabet);
    let mut tokens = Vec::with_capacity(last.len() / 2 + 16);
    let mut zeros = 0usize;
    let mut head = recent[0];
    for &byte in last {
        if head == byte {
            zeros += 1;
        } else {
            if zeros != 0 {
                emit_zeroes(&mut tokens, zeros);
                zeros = 0;
            }
            if recent[1] == byte {
                recent[1] = head;
                head = byte;
                recent[0] = byte;
                tokens.push(2);
            } else {
                let mut position = 2;
                while recent[position] != byte {
                    position += 1;
                }
                recent.copy_within(..position, 1);
                head = byte;
                recent[0] = byte;
                tokens.push((position + 1) as u16);
            }
        }
    }
    if zeros != 0 {
        emit_zeroes(&mut tokens, zeros);
    }
    tokens.push((alpha_len + 1) as u16);
    tokens
}

#[inline(always)]
fn emit_zeroes(tokens: &mut Vec<u16>, mut count: usize) {
    while count != 0 {
        count -= 1;
        tokens.push((count & 1) as u16);
        count >>= 1;
    }
}

pub(super) fn from_tokens(
    tokens: &[u16],
    alphabet: &[u8],
    capacity: usize,
) -> io::Result<(Vec<u8>, [u32; 256])> {
    let mut recent = [0u8; 256];
    let alpha_len = alphabet.len();
    recent[..alpha_len].copy_from_slice(alphabet);
    let mut last = Vec::with_capacity(tokens.len().min(capacity));
    let mut counts = [0u32; 256];
    let eob = alpha_len + 1;
    let mut repeats = 0usize;
    let mut place = 1usize;
    for &token in tokens {
        let symbol = usize::from(token);
        if symbol < 2 {
            repeats += place * (symbol + 1);
            if repeats > capacity - last.len() {
                return Err(invalid("bzip2 MTF run exceeds the block"));
            }
            place <<= 1;
        } else {
            if repeats != 0 {
                let head = recent[0];
                counts[usize::from(head)] += repeats as u32;
                last.resize(last.len() + repeats, head);
                repeats = 0;
                place = 1;
            }
            if symbol == eob {
                return Ok((last, counts));
            }
            if last.len() == capacity {
                return Err(invalid("bzip2 MTF symbols exceed the block"));
            }
            let position = symbol - 1;
            let byte = recent[position];
            counts[usize::from(byte)] += 1;
            last.push(byte);
            if position == 1 {
                recent[1] = recent[0];
                recent[0] = byte;
            } else {
                recent.copy_within(..position, 1);
                recent[0] = byte;
            }
        }
    }
    Err(invalid("missing bzip2 end-of-block symbol"))
}

pub(super) fn invert_with_budget(
    last: &[u8],
    mut starts: [u32; 256],
    row: usize,
    output: &mut Vec<u8>,
    limit: usize,
    shared_budget: Option<&SharedBudget>,
) -> io::Result<()> {
    const BUDGET_CHUNK: usize = 64 * 1024;
    let len = last.len();
    if row >= len {
        return Err(invalid("invalid bzip2 BWT origin"));
    }
    if shared_budget.is_some_and(SharedBudget::is_exceeded) {
        return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
    }
    offsets(&mut starts);
    let mut links = vec![0u32; len];
    for (position, &byte) in last.iter().enumerate() {
        let slot = &mut starts[usize::from(byte)];
        links[*slot as usize] = ((position as u32) << 8) | u32::from(byte);
        *slot += 1;
    }
    let max_local = limit.saturating_sub(output.len());
    let mut remaining = match shared_budget {
        Some(budget) => {
            let initial = len.min(max_local).clamp(1, BUDGET_CHUNK);
            if len == 0 {
                0
            } else {
                budget
                    .try_reserve(1, initial)
                    .ok_or_else(|| invalid("bzip2 decoded bytes exceed the preset limit"))?
            }
        }
        None => max_local,
    };
    let mut local_cap = max_local;
    output.reserve(len.min(remaining));
    let mut row = row;
    let mut prior = 0u8;
    let mut repeated = 0u8;
    let links = links.as_slice();
    for _ in 0..len {
        let link = links[row];
        row = (link >> 8) as usize;
        let byte = link as u8;
        if repeated == 4 {
            let count = usize::from(byte);
            if count > local_cap {
                if let Some(budget) = shared_budget {
                    budget.release(remaining);
                }
                return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
            }
            if count > remaining {
                let need = count - remaining;
                let Some(budget) = shared_budget else {
                    return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
                };
                let want = need.max(BUDGET_CHUNK).min(local_cap - remaining);
                let Some(got) = budget.try_reserve(need, want) else {
                    return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
                };
                remaining += got;
            }
            output.resize(output.len() + count, prior);
            remaining -= count;
            local_cap -= count;
            repeated = 0;
        } else {
            if local_cap == 0 {
                if let Some(budget) = shared_budget {
                    budget.release(remaining);
                }
                return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
            }
            if remaining == 0 {
                let Some(budget) = shared_budget else {
                    return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
                };
                let want = BUDGET_CHUNK.min(local_cap);
                let Some(got) = budget.try_reserve(1, want) else {
                    return Err(invalid("bzip2 decoded bytes exceed the preset limit"));
                };
                remaining += got;
            }
            output.push(byte);
            remaining -= 1;
            local_cap -= 1;
            repeated = if prior == byte { repeated + 1 } else { 1 };
            prior = byte;
        }
    }
    if let Some(budget) = shared_budget {
        budget.release(remaining);
    }
    if repeated == 4 {
        return Err(invalid("bzip2 first-stage RLE is missing a count"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::bwt;

    #[test]
    fn suffix_transform_matches_circular_sort_for_short_and_periodic_strings() {
        for len in 1..=8usize {
            for mut digits in 0..3usize.pow(len as u32) {
                let bytes: Vec<_> = (0..len)
                    .map(|_| {
                        let symbol = (digits % 3) as u8;
                        digits /= 3;
                        symbol
                    })
                    .collect();
                let mut rotations: Vec<_> = (0..len).collect();
                let rotation = |start: usize| bytes[start..].iter().chain(&bytes[..start]);
                rotations.sort_by(|&left, &right| rotation(left).cmp(rotation(right)));
                let (last, original_row) = bwt(&bytes);
                let expected: Vec<_> = rotations
                    .iter()
                    .map(|&start| bytes[(start + len - 1) % len])
                    .collect();
                assert_eq!(last, expected, "{bytes:?}");
                assert!(rotation(rotations[original_row]).eq(bytes.iter()));
            }
        }
    }

    #[test]
    fn bwt_handles_pathological_and_repetitive_blocks() {
        let cases: Vec<Vec<u8>> = vec![
            vec![b'a'; 1000],
            b"ab".repeat(500),
            b"abc".repeat(333),
            b"mississippi".repeat(100),
            (0..512).map(|i| (i % 256) as u8).collect(),
            (0..512).rev().map(|i| (i % 256) as u8).collect(),
            b"ababa".to_vec(),
            b"aaab".to_vec(),
            b"aabaabaa".to_vec(),
        ];
        for bytes in cases {
            let len = bytes.len();
            let mut rotations: Vec<usize> = (0..len).collect();
            let rotation = |start: usize| bytes[start..].iter().chain(&bytes[..start]);
            rotations.sort_by(|&l, &r| rotation(l).cmp(rotation(r)));
            let expected: Vec<u8> = rotations
                .iter()
                .map(|&s| bytes[(s + len - 1) % len])
                .collect();
            let (last, row) = bwt(&bytes);
            assert_eq!(last, expected);
            assert!(rotation(rotations[row]).eq(bytes.iter()));
        }

        // Verify >= 2048-byte DivSufSort path against reference inverse BWT and exact small-path BWT.
        let large_cases: Vec<Vec<u8>> = vec![
            vec![b'z'; 4096],
            b"ab".repeat(2048),
            b"mississippi".repeat(300),
            (0..5000usize)
                .map(|i| ((i.wrapping_mul(2654435761) >> 24) & 0xff) as u8)
                .collect(),
        ];
        for bytes in large_cases {
            let (last, row) = bwt(&bytes);
            let mut starts = [0u32; 256];
            for &b in &last {
                starts[usize::from(b)] += 1;
            }
            super::offsets(&mut starts);
            let mut links = vec![0u32; last.len()];
            for (pos, &b) in last.iter().enumerate() {
                let s = &mut starts[usize::from(b)];
                links[*s as usize] = ((pos as u32) << 8) | u32::from(b);
                *s += 1;
            }
            let mut r = row;
            let mut recovered = Vec::with_capacity(bytes.len());
            for _ in 0..bytes.len() {
                let link = links[r];
                r = (link >> 8) as usize;
                recovered.push(link as u8);
            }
            assert_eq!(recovered, bytes);
        }
    }
}
