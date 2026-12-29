//! GIF's LZW: the bit packer, the dictionary trie and the parse Exact mode uses.
//!
//! The coder works the way a decoder does, so that what it writes decodes the way it plans. After
//! a clear code the decoder defines no entry for the first code; for every later code it defines
//! one, numbered from `clear + 2`, until entry 4095 exists; then it defines no more. A code is
//! written with as many bits as the decoder, after the codes before it, needs for the largest
//! code it could receive next. [`code_width`] is that rule, and every other piece of the crate
//! that writes or parses codes asks it. [`packed_len`] sums the same width schedule
//! over clear-delimited runs without constructing a byte buffer.

mod distance;
mod exact_parse;
mod packer;
pub(crate) mod rd_parse;
mod trie;

pub(crate) use exact_parse::parse_lazy;
#[cfg(test)]
pub(crate) use exact_parse::Parsed;
pub(crate) use exact_parse::{parse, Alt, ClearPolicy, ParseSpec, Prefer, HAS_COLOUR, T_OK};
pub(crate) use packer::BitPacker;
pub(crate) use trie::Trie;

/// The dictionary holds codes 0..4096.
pub(crate) const TABLE_SIZE: u16 = 4096;

/// The smallest LZW minimum code size that holds `symbols` different index values
/// (0..symbols). GIF allows 2 to 8 for the images we write.
pub(crate) fn min_code_size(symbols: usize) -> u8 {
    let bits = usize::BITS - symbols.saturating_sub(1).leading_zeros();
    (bits as u8).max(2)
}

/// Bits of the code that follows `emitted` data codes since the last clear code (the clear code
/// itself, the first data code and the end code included).
///
/// After `emitted` codes the decoder's next free entry is `clear + 1 + emitted` (capped at
/// 4096, where it stops defining entries). It raises the width when that number reaches a power
/// of two, because the next code it receives may be that very entry.
pub(crate) fn code_width(min_code_size: u8, emitted: u32) -> u8 {
    let start = min_code_size + 1;
    if emitted == 0 {
        return start;
    }
    let next = ((1u32 << min_code_size) + 1 + emitted).min(u32::from(TABLE_SIZE));
    if next >= u32::from(TABLE_SIZE) {
        return 12;
    }
    let needed = (u32::BITS - next.leading_zeros()) as u8;
    needed.max(start)
}

/// The packed bytes of a code stream (clear and end codes included, as the parse produces it).
pub(crate) fn pack(codes: &[u16], min_code_size: u8) -> Vec<u8> {
    let clear = 1u16 << min_code_size;
    let mut packer = BitPacker::with_capacity(codes.len() * 3 / 2 + 8);
    let mut emitted = 0u32;
    for &code in codes {
        packer.push(code, code_width(min_code_size, emitted));
        if code == clear {
            emitted = 0;
        } else {
            emitted += 1;
        }
    }
    packer.finish()
}

/// Narrow an unused literal alphabet without changing phrase boundaries. Initial
/// literals keep their indices; clear/end and dictionary codes shift together.
/// When the old dictionary fills, the new decoder may add extra entries, but
/// the stream never references those entries before its next clear.
pub(crate) fn without_literal(data: &[u8], from: u8, to: u8, unused: u8) -> Option<Vec<u8>> {
    if !(2..=8).contains(&from) || !(2..=from).contains(&to) {
        return None;
    }
    let old_clear = 1u16 << from;
    let new_clear = 1u16 << to;
    let shift = old_clear - new_clear;
    let mut packed = BitPacker::with_capacity(data.len());
    let (mut bit, mut emitted, mut started) = (0usize, 0u32, false);
    loop {
        let width = code_width(from, emitted);
        let end = bit.checked_add(usize::from(width))?;
        if end > data.len().checked_mul(8)? {
            return None;
        }
        let byte = bit / 8;
        let word = (0..3).fold(0u32, |word, i| {
            word | (u32::from(data.get(byte + i).copied().unwrap_or(0)) << (8 * i))
        });
        let code = ((word >> (bit % 8)) & ((1 << width) - 1)) as u16;
        bit = end;
        if !started && code != old_clear {
            return None;
        }
        started = true;
        let narrowed = if code < old_clear {
            if code >= new_clear || code == u16::from(unused) {
                return None;
            }
            code
        } else {
            if code > old_clear + 1
                && (emitted == 0
                    || u32::from(code) > (u32::from(old_clear) + 1 + emitted).min(4095))
            {
                return None;
            }
            code - shift
        };
        packed.push(narrowed, code_width(to, emitted));
        if code == old_clear + 1 {
            return Some(packed.finish());
        }
        emitted = if code == old_clear {
            0
        } else {
            emitted.checked_add(1)?
        };
    }
}

/// The exact payload length of `pack`, including its final partial byte, without
/// constructing that payload. Code widths depend only on position since a clear.
pub(crate) fn packed_len(codes: &[u16], min_code_size: u8) -> usize {
    let clear = 1u16 << min_code_size;
    let bits: u64 = codes
        .split_inclusive(|&code| code == clear)
        .map(|run| {
            let mut from = 0;
            let mut bits = 0;
            for width in min_code_size + 1..12 {
                let to = run.len().min((1usize << width) - usize::from(clear) - 1);
                bits += (to - from) as u64 * u64::from(width);
                if to == run.len() {
                    return bits;
                }
                from = to;
            }
            bits + (run.len() - from) as u64 * 12
        })
        .sum();
    bits.div_ceil(8) as usize
}

/// Joins complete streams from the same palette, preserving every dictionary reset.
fn join_bands(mut first: Vec<u16>, mut second: Vec<u16>, m: u8) -> Vec<u16> {
    debug_assert!((2..=8).contains(&m));
    let clear = 1u16 << m;
    debug_assert_eq!(first.first(), Some(&clear));
    debug_assert_eq!(first.last(), Some(&(clear + 1)));
    debug_assert_eq!(second.first(), Some(&clear));
    debug_assert_eq!(second.last(), Some(&(clear + 1)));
    first.pop();
    first.reserve_exact(second.len());
    first.append(&mut second);
    first
}

/// Reparse one already-chosen index plane without changing a pixel. The lossy parser chooses
/// symbols while building its dictionary; once those choices are fixed, Exact's longest-match
/// walk can sometimes describe the same plane with fewer codes. Reuse its dictionary and cells
/// across the selected frames of one probe.
pub(crate) struct FixedReparse {
    trie: Trie,
    cells: Vec<u16>,
}

impl FixedReparse {
    pub(crate) fn new() -> Self {
        Self {
            trie: Trie::new(),
            cells: Vec::new(),
        }
    }

    pub(crate) fn pack(
        &mut self,
        indices: &[u8],
        t_symbol: u8,
        min_code_size: u8,
        clear: ClearPolicy,
    ) -> Vec<u8> {
        self.cells.clear();
        self.cells.extend(indices.iter().map(|&index| {
            if index == t_symbol {
                T_OK
            } else {
                HAS_COLOUR | u16::from(index)
            }
        }));
        let spec = ParseSpec {
            min_code_size,
            t_symbol,
            alt: Alt::ColourOnly,
            clear,
        };
        let mut parsed = parse(&self.cells, &spec, &mut self.trie)
            .expect("every fixed index has a legal symbol");
        if parsed.filled && clear != ClearPolicy::Eager {
            if let Some(lazy) = parse_lazy(&self.cells, &spec, &mut self.trie) {
                if lazy.bits < parsed.bits {
                    parsed = lazy;
                }
            }
        }
        pack(&parsed.codes, min_code_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{Block, PlayedDelay, Repeat};
    use crate::source::{Disposal, Rect};
    use crate::testutil::decode_indices;
    use crate::write::{self, Layout, OutFrame};

    #[test]
    fn alphabet_remapping_checks_truncation_and_preserves_special_next_entry_codes() {
        let indices = vec![0u8; 50_000];
        let packed = FixedReparse::new().pack(&indices, 4, 3, ClearPolicy::Never);
        let narrowed = without_literal(&packed, 3, 2, 4).unwrap();
        let frame = OutFrame {
            rect: Rect::full(250, 200),
            delay: PlayedDelay::from_centiseconds(5),
            disposal: Disposal::Keep,
            transparent: None,
            local: None,
            min_code_size: 2,
            data: narrowed,
        };
        let bytes = write::write(
            &Layout {
                canvas: (250, 200),
                repeat: Repeat::Once,
                blocks: &[],
                global: Some(&[[0, 0, 0]; 4]),
            },
            &[frame],
        );
        let mut reader = gif::DecodeOptions::new()
            .read_info(bytes.as_slice())
            .unwrap();
        assert_eq!(
            reader.read_next_frame().unwrap().unwrap().buffer.as_ref(),
            indices.as_slice()
        );
        for end in 0..packed.len() {
            assert!(without_literal(&packed[..end], 3, 2, 4).is_none());
        }
        assert!(without_literal(&pack(&[8, 4, 9], 3), 3, 2, 4).is_none());
        assert!(without_literal(&pack(&[0, 9], 3), 3, 2, 4).is_none());
    }

    fn assert_joined_bands(
        first: Vec<u16>,
        second: Vec<u16>,
        m: u8,
        first_indices: &[u8],
        second_indices: &[u8],
    ) {
        let clear = 1u16 << m;
        let clears = first.iter().chain(&second).filter(|&&c| c == clear).count();
        let joined = join_bands(first, second, m);
        assert_eq!(joined.iter().filter(|&&c| c == clear).count(), clears);
        assert_eq!(joined.iter().filter(|&&c| c == clear + 1).count(), 1);
        assert_eq!(packed_len(&joined, m), pack(&joined, m).len());
        let expected = [first_indices, second_indices].concat();
        if expected.is_empty() {
            // A zero-pixel plane cannot be represented by the GIF frame test helper.
            assert_eq!(joined, [clear, clear, clear + 1]);
        } else {
            let width = u16::try_from(expected.len()).expect("bounded test plane");
            let decoded = decode_indices(&joined, m, width, 1).expect("joined stream decodes");
            assert_eq!(decoded, expected, "min={m}");
        }
    }

    #[test]
    fn joined_bands_round_trip_at_every_width_transition() {
        for m in 2..=8 {
            let clear = 1u16 << m;
            for width in m + 1..=12 {
                let boundary = (1usize << width) - usize::from(clear) - 1;
                for size in [boundary - 1, boundary, boundary + 1] {
                    let first_indices: Vec<u8> =
                        (0..size).map(|i| (i % usize::from(clear)) as u8).collect();
                    let second_indices: Vec<u8> = (0..size + 1)
                        .map(|i| ((i + 1) % usize::from(clear)) as u8)
                        .collect();
                    let mut first = vec![clear];
                    first.extend(first_indices.iter().map(|&i| u16::from(i)));
                    first.push(clear + 1);
                    let mut second = vec![clear];
                    second.extend(second_indices.iter().map(|&i| u16::from(i)));
                    second.push(clear + 1);
                    assert_joined_bands(first, second, m, &first_indices, &second_indices);
                }
            }
        }
    }

    #[test]
    fn joined_bands_reset_dictionary_references_at_the_seam() {
        for m in 2..=8 {
            let clear = 1u16 << m;
            assert_joined_bands(
                vec![clear, 0, clear + 2, clear + 1],
                vec![clear, 1, clear + 2, clear + 3, clear + 1],
                m,
                &[0; 3],
                &[1; 6],
            );
        }
    }

    #[test]
    fn joined_bands_preserve_full_dictionaries_and_repeated_clears() {
        for m in 2..=8 {
            let clear = 1u16 << m;
            // Literal codes fill the decoder's dictionary, then keep using it at 12 bits.
            let mut first = vec![clear];
            first.extend(std::iter::repeat_n(0, 4200));
            first.extend([clear, clear, 0, clear + 2, clear + 3, clear + 1]);
            let mut second = vec![clear, clear, 1, clear + 2, clear + 3, clear];
            second.extend(std::iter::repeat_n(clear - 1, 4200));
            second.extend([clear, clear, clear + 1]);
            let first_indices = vec![0; 4206];
            let mut second_indices = vec![1; 6];
            second_indices.extend(std::iter::repeat_n((clear - 1) as u8, 4200));
            assert_joined_bands(first, second, m, &first_indices, &second_indices);
        }
    }

    #[test]
    fn joined_bands_accept_empty_upper_or_lower_planes() {
        for m in 2..=8 {
            let clear = 1u16 << m;
            for (upper_empty, lower_empty) in [(true, false), (false, true), (true, true)] {
                let first = if upper_empty {
                    vec![clear, clear + 1]
                } else {
                    vec![clear, 0, clear + 2, clear + 1]
                };
                let second = if lower_empty {
                    vec![clear, clear + 1]
                } else {
                    vec![clear, 1, clear + 2, clear + 1]
                };
                let first_indices: &[u8] = if upper_empty { &[] } else { &[0; 3] };
                let second_indices: &[u8] = if lower_empty { &[] } else { &[1; 3] };
                assert_joined_bands(first, second, m, first_indices, second_indices);
            }
        }
    }

    #[test]
    fn payload_length_matches_packing_at_every_width_change_and_clear() {
        for m in 2..=8 {
            let clear = 1u16 << m;
            let mut sizes = vec![0, 1, 2, 4096, 8192, 65_536];
            for width in m + 1..=12 {
                let boundary = (1usize << width) - usize::from(clear) - 1;
                sizes.extend([boundary - 1, boundary, boundary + 1]);
            }
            assert_eq!(packed_len(&[], m), 0);
            assert_eq!(
                packed_len(&[clear, clear, clear + 1], m),
                pack(&[clear, clear, clear + 1], m).len()
            );
            for size in sizes {
                let mut codes = vec![clear];
                codes.extend(std::iter::repeat_n(0, size));
                codes.extend([clear, clear]);
                codes.extend(std::iter::repeat_n(1, size / 2));
                codes.push(clear + 1);
                assert_eq!(
                    packed_len(&codes, m),
                    pack(&codes, m).len(),
                    "min={m}, size={size}"
                );
            }
        }
    }

    #[test]
    fn fixed_reparse_keeps_every_index_for_each_code_width() {
        let mut reparse = FixedReparse::new();
        for m in [2u8, 3, 6, 8] {
            let symbols = 1usize << m;
            let t = (symbols - 1) as u8;
            let (width, height) = if m == 8 { (250u16, 200u16) } else { (32, 32) };
            let mut random = 7u32;
            let indices: Vec<u8> = (0..usize::from(width) * usize::from(height))
                .map(|i| {
                    if i % 11 == 0 {
                        t
                    } else if m == 8 {
                        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (random % u32::from(t)) as u8
                    } else {
                        ((i / 7 + i % 5) % usize::from(t)) as u8
                    }
                })
                .collect();
            for clear in [ClearPolicy::Eager, ClearPolicy::Retroactive] {
                let frame = OutFrame {
                    rect: Rect {
                        x: 0,
                        y: 0,
                        w: width,
                        h: height,
                    },
                    delay: PlayedDelay::from_centiseconds(10),
                    disposal: Disposal::Keep,
                    transparent: Some(t),
                    local: Some(vec![[0, 0, 0]; symbols]),
                    min_code_size: m,
                    data: reparse.pack(&indices, t, m, clear),
                };
                let bytes = write::write(
                    &Layout {
                        canvas: (width, height),
                        repeat: Repeat::Once,
                        blocks: &[] as &[Block],
                        global: None,
                    },
                    &[frame],
                );
                let mut options = gif::DecodeOptions::new();
                options.set_color_output(gif::ColorOutput::Indexed);
                options.check_lzw_end_code(true);
                let mut decoder = options.read_info(&bytes[..]).expect("GIF decodes");
                let decoded = decoder
                    .read_next_frame()
                    .expect("frame decodes")
                    .expect("frame exists");
                assert_eq!(decoded.buffer.as_ref(), indices, "code size {m}, {clear:?}");
            }
        }
    }

    #[test]
    fn widths_follow_the_decoders_table() {
        // Minimum code size 2: codes 0-3, clear 4, end 5, entries from 6.
        let widths: Vec<u8> = (0..8).map(|emitted| code_width(2, emitted)).collect();
        assert_eq!(widths, [3, 3, 3, 4, 4, 4, 4, 4]);
        // Entry 4095 is the last; from there the width stays at 12.
        assert_eq!(code_width(2, 4090), 12);
        assert_eq!(code_width(2, 4091), 12);
        assert_eq!(code_width(2, 1_000_000), 12);
        // The width goes from 11 to 12 when the next free entry is 2048.
        assert_eq!(code_width(8, 2048 - 257 - 1), 11);
        assert_eq!(code_width(8, 2048 - 257), 12);
    }

    use crate::testutil::{round_trip, Rng};

    fn spec(m: u8, t: u8, alt: Alt, clear: ClearPolicy) -> ParseSpec {
        ParseSpec {
            min_code_size: m,
            t_symbol: t,
            alt,
            clear,
        }
    }

    /// Cells of random colours from `colours` symbols, in runs, with T legal at `t_percent`.
    fn random_cells(
        rng: &mut Rng,
        n: usize,
        colours: u8,
        t: u8,
        t_percent: u64,
        run: u64,
    ) -> Vec<u16> {
        let mut cells = Vec::with_capacity(n);
        let mut symbol = 0u8;
        while cells.len() < n {
            if rng.below(run) == 0 {
                symbol = rng.below(u64::from(colours)) as u8;
                if symbol == t {
                    symbol = (symbol + 1) % colours;
                }
            }
            let mut cell = HAS_COLOUR | u16::from(symbol);
            if rng.chance(t_percent) {
                cell |= T_OK;
            }
            cells.push(cell);
        }
        cells
    }

    #[test]
    fn plain_symbols_round_trip_at_every_code_size() {
        let mut rng = Rng(7);
        for m in 2..=8u8 {
            let symbols = (1u64 << m) as u8 as u64;
            let symbols = if m == 8 { 256 } else { symbols };
            let cells: Vec<u16> = (0..6000)
                .map(|_| HAS_COLOUR | (rng.below(symbols) as u16))
                .collect();
            round_trip(
                &cells,
                &spec(m, 0, Alt::ColourOnly, ClearPolicy::Eager),
                100,
            );
        }
    }

    #[test]
    fn every_code_width_is_reached_and_survives() {
        // Compressible data in a 4-symbol alphabet takes the dictionary through every width
        // from 3 to 12 bits and past the 4096 limit, with and without a clear.
        let mut rng = Rng(11);
        let cells = random_cells(&mut rng, 400_000, 4, 255, 0, 40);
        for clear in [
            ClearPolicy::Eager,
            ClearPolicy::Never,
            ClearPolicy::Forward,
            ClearPolicy::Retroactive,
        ] {
            let parsed = round_trip(&cells, &spec(2, 0, Alt::ColourOnly, clear), 200);
            assert!(parsed.filled, "{clear:?} should have filled the dictionary");
            let widths: std::collections::BTreeSet<u8> = {
                let mut emitted = 0u32;
                let mut seen = std::collections::BTreeSet::new();
                for &code in &parsed.codes {
                    seen.insert(code_width(2, emitted));
                    emitted = if code == 4 { 0 } else { emitted + 1 };
                }
                seen
            };
            assert_eq!(widths, (3..=12).collect());
        }
    }

    #[test]
    fn a_full_dictionary_without_clear_adds_nothing() {
        let mut rng = Rng(5);
        let cells = random_cells(&mut rng, 200_000, 16, 255, 0, 6);
        let never = round_trip(
            &cells,
            &spec(4, 0, Alt::ColourOnly, ClearPolicy::Never),
            200,
        );
        assert!(never.filled);
        assert!(
            !never.codes[1..].contains(&16),
            "no clear code after the first"
        );
        let eager = round_trip(
            &cells,
            &spec(4, 0, Alt::ColourOnly, ClearPolicy::Eager),
            200,
        );
        assert!(eager.codes.iter().filter(|&&c| c == 16).count() > 1);
    }

    #[test]
    fn runs_of_one_symbol_use_kwkwk_with_t() {
        // A run is the KwKwK case at every step; here the symbols alternate between a colour
        // and T, and the screen allows either, so the parse changes its mind inside the run.
        let t = 3u8;
        for m in [2u8, 3, 8] {
            for pattern in 0..8u32 {
                let cells: Vec<u16> = (0..2000usize)
                    .map(|i| {
                        let both = HAS_COLOUR | T_OK | 1;
                        match (pattern >> (i % 3)) & 1 {
                            0 => both,
                            _ if i % 7 == 0 => HAS_COLOUR | 1,
                            _ => T_OK,
                        }
                    })
                    .collect();
                for alt in [
                    Alt::Both(Prefer::Colour),
                    Alt::Both(Prefer::T),
                    Alt::ColourOnly,
                    Alt::TOnly,
                ] {
                    round_trip(&cells, &spec(m, t, alt, ClearPolicy::Eager), 100);
                }
            }
        }
    }

    #[test]
    fn wildcard_parse_with_random_legal_choices() {
        let mut rng = Rng(99);
        for m in [2u8, 3, 5, 8] {
            let colours = if m == 8 { 255 } else { (1u8 << m) - 1 };
            let t = colours;
            for t_percent in [10u64, 50, 90] {
                let cells = random_cells(&mut rng, 30_000, colours, t, t_percent, 5);
                for alt in [Alt::Both(Prefer::Colour), Alt::Both(Prefer::T), Alt::TOnly] {
                    for clear in [
                        ClearPolicy::Eager,
                        ClearPolicy::Never,
                        ClearPolicy::Retroactive,
                    ] {
                        round_trip(&cells, &spec(m, t, alt, clear), 100);
                    }
                }
            }
        }
    }

    #[test]
    fn two_hundred_fifty_five_colours_and_t_fill_the_code_size() {
        let mut rng = Rng(3);
        // 255 colours and T = 255: eight bits, the clear code is 256.
        let cells = random_cells(&mut rng, 40_000, 255, 255, 40, 3);
        round_trip(
            &cells,
            &spec(8, 255, Alt::Both(Prefer::T), ClearPolicy::Eager),
            200,
        );
        // 256 colours and no T at all.
        let plain: Vec<u16> = (0..40_000)
            .map(|_| HAS_COLOUR | rng.below(256) as u16)
            .collect();
        round_trip(
            &plain,
            &spec(8, 0, Alt::ColourOnly, ClearPolicy::Eager),
            200,
        );
    }

    #[test]
    fn minimum_code_sizes() {
        assert_eq!(min_code_size(1), 2);
        assert_eq!(min_code_size(4), 2);
        assert_eq!(min_code_size(5), 3);
        assert_eq!(min_code_size(255), 8);
        assert_eq!(min_code_size(256), 8);
    }
}
