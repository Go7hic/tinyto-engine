//! Colour tables: the global table of an animation and the lookups the frame encoder uses.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A hasher for pixel words. They are plain words, so one multiplication spreads them, and a
/// tally of every pixel of a large animation does not wait on SipHash. Lookups only: no output
/// ever depends on the iteration order of a map.
#[derive(Default)]
pub(super) struct WordHasher(u64);

impl Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.0 = u64::from(value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub(super) type WordMap<V> = HashMap<u32, V, BuildHasherDefault<WordHasher>>;

/// An optional replay census retains at most 256 sets of at most 255 colours.
/// Includes sets, maps, rankings and one retained 512-KiB pricing cache.
pub(crate) const SHARING_EXTRA_BYTES: u64 = 1 << 20;

/// Colours which must travel together to remove a frame's local table.
pub(super) struct ColourGroup {
    pub colours: Vec<u32>,
    pub bytes: u64,
}

/// How often a colour is drawn: in how many frames, and in how many pixels in all.
#[derive(Clone, Copy, Default)]
pub(super) struct Usage {
    pub frames: u32,
    pub pixels: u64,
}

/// The colour table every frame may use, most used colours first, so most frames need few bits
/// per pixel.
pub(super) struct GlobalTable {
    pub colours: Vec<[u8; 3]>,
    pub index: WordMap<u8>,
}

impl GlobalTable {
    /// Build a second replay candidate by buying complete frame colour sets.
    /// The benefit per added slot chooses the next set; actual encoded bytes,
    /// including the global header, decide whether this candidate is used.
    pub(super) fn for_groups(groups: &[ColourGroup], usage: &WordMap<Usage>) -> Option<Self> {
        if usage.len() <= 255 || groups.is_empty() {
            return None;
        }
        let mut chosen: WordMap<u8> = WordMap::default();
        let mut colours = Vec::new();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for (i, group) in groups.iter().enumerate() {
                let missing = group
                    .colours
                    .iter()
                    .filter(|c| !chosen.contains_key(c))
                    .count();
                if missing == 0 || missing > 255 - colours.len() {
                    continue;
                }
                let better = best.is_none_or(|(j, old_missing)| {
                    let old = &groups[j];
                    (u128::from(group.bytes) * old_missing as u128)
                        .cmp(&(u128::from(old.bytes) * missing as u128))
                        .then_with(|| old.colours.cmp(&group.colours))
                        .is_gt()
                });
                if better {
                    best = Some((i, missing));
                }
            }
            let Some((i, _)) = best else { break };
            for &colour in &groups[i].colours {
                if let std::collections::hash_map::Entry::Vacant(entry) = chosen.entry(colour) {
                    entry.insert(colours.len() as u8);
                    colours.push(rgb_of(colour));
                }
            }
        }
        // Fill unused slots in the existing stable popularity order. This can
        // cover additional frames without disturbing the complete-set prefixes.
        let popular = Self::new(usage)?;
        for colour in popular.colours {
            let bits = crate::Px::rgb(colour).bits();
            if colours.len() < 255 && !chosen.contains_key(&bits) {
                chosen.insert(bits, colours.len() as u8);
                colours.push(colour);
            }
        }
        Some(Self {
            colours,
            index: chosen,
        })
    }

    /// The (up to) 256 colours that the most frames draw, and among those the ones with the
    /// most pixels. None when nothing is drawn.
    pub(super) fn new(usage: &WordMap<Usage>) -> Option<GlobalTable> {
        let mut ranked: Vec<(u32, Usage)> = usage.iter().map(|(&px, &u)| (px, u)).collect();
        ranked.sort_unstable_by(|a, b| {
            b.1.frames
                .cmp(&a.1.frames)
                .then(b.1.pixels.cmp(&a.1.pixels))
                .then(a.0.cmp(&b.0))
        });
        ranked.truncate(256);
        if ranked.is_empty() {
            return None;
        }
        let mut colours = Vec::with_capacity(ranked.len());
        let mut index = WordMap::default();
        for (slot, (bits, _)) in ranked.into_iter().enumerate() {
            colours.push(rgb_of(bits));
            index.insert(bits, slot as u8);
        }
        Some(GlobalTable { colours, index })
    }

    /// Give the endpoints a shared six-bit prefix when it helps their required
    /// colours and does not widen any frame's first-pass draw.
    pub(super) fn prioritize_endpoint_colours(&mut self, steps: &WordMap<u16>, frame_count: usize) {
        if !(65..=127).contains(&self.colours.len()) {
            return;
        }
        let endpoints = 1 | 1u16 << (frame_count - 1);
        let belongs = |rgb| steps[&crate::Px::rgb(rgb).bits()] & endpoints != 0;
        let prefix_len = self.colours.iter().filter(|&&rgb| belongs(rgb)).count();
        // Leave a free index for transparency in the six-bit alphabet.
        if !(33..=63).contains(&prefix_len) || !self.colours[64..].iter().copied().any(belongs) {
            return;
        }
        let mut reordered = self.colours.clone();
        reordered.sort_by_key(|&rgb| !belongs(rgb));
        let widths = |colours: &[[u8; 3]]| {
            let mut highest = [0; 16];
            for (slot, &rgb) in colours.iter().enumerate() {
                let mut drawn = steps[&crate::Px::rgb(rgb).bits()];
                while drawn != 0 {
                    let frame = drawn.trailing_zeros() as usize;
                    highest[frame] = slot;
                    drawn &= drawn - 1;
                }
            }
            highest.map(|slot| crate::lzw::min_code_size(slot + 1))
        };
        let before = widths(&self.colours);
        let after = widths(&reordered);
        if before == after || before.into_iter().zip(after).any(|(old, new)| new > old) {
            return;
        }
        for (slot, &rgb) in reordered.iter().enumerate() {
            self.index.insert(crate::Px::rgb(rgb).bits(), slot as u8);
        }
        self.colours = reordered;
    }
}

pub(super) fn rgb_of(bits: u32) -> [u8; 3] {
    let [r, g, b, _] = bits.to_le_bytes();
    [r, g, b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::Px;

    #[test]
    fn complete_colour_sets_win_over_interleaved_popularity() {
        let mut usage = WordMap::default();
        let mut groups = Vec::new();
        for group in 0..4u32 {
            let colours: Vec<_> = (0..100u32).map(|i| 0xff50_0000 | (4 * i + group)).collect();
            for &colour in &colours {
                usage.insert(
                    colour,
                    Usage {
                        frames: 3,
                        pixels: 300,
                    },
                );
            }
            groups.push(ColourGroup {
                colours,
                bytes: 3 * 384,
            });
        }
        let popular = GlobalTable::new(&usage).unwrap();
        assert!(groups
            .iter()
            .all(|g| g.colours.iter().any(|c| !popular.index.contains_key(c))));
        let candidate = GlobalTable::for_groups(&groups, &usage).unwrap();
        assert_eq!(candidate.colours.len(), 255);
        assert_eq!(
            groups
                .iter()
                .filter(|g| g.colours.iter().all(|c| candidate.index.contains_key(c)))
                .count(),
            2
        );
        groups.reverse();
        assert_eq!(
            GlobalTable::for_groups(&groups, &usage).unwrap().colours,
            candidate.colours
        );
    }

    #[test]
    fn most_used_colours_come_first() {
        let mut usage = WordMap::default();
        let a = Px::opaque(1, 1, 1).bits();
        let b = Px::opaque(2, 2, 2).bits();
        let c = Px::opaque(3, 3, 3).bits();
        usage.insert(
            a,
            Usage {
                frames: 1,
                pixels: 900,
            },
        );
        usage.insert(
            b,
            Usage {
                frames: 3,
                pixels: 10,
            },
        );
        usage.insert(
            c,
            Usage {
                frames: 3,
                pixels: 20,
            },
        );
        let table = GlobalTable::new(&usage).unwrap();
        assert_eq!(table.colours, vec![[3, 3, 3], [2, 2, 2], [1, 1, 1]]);
        assert_eq!(table.index[&a], 2);
    }
}
