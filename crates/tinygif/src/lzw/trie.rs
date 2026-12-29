//! The encoder's dictionary: strings of index values as paths of (parent code, next symbol)
//! edges. Entry numbers are decoder codes, so a node is its code.

use super::TABLE_SIZE;

const SLOTS: usize = 2 * TABLE_SIZE as usize;

struct Core {
    /// Open-addressing table of edges. `keys` holds `(parent << 8 | symbol) + 1`, 0 for empty.
    keys: Box<[u32]>,
    children: Box<[u16]>,
    /// First symbol of the string of each code.
    first: Box<[u8]>,
    next: u16,
    last_slot: usize,
}

#[derive(Default)]
struct Dense {
    table: Vec<u16>,
    rows: Vec<u32>,
    generation: u32,
}

// Keep the original hash metadata as a prefix for the unchanged wide-alphabet path.
#[repr(C)]
pub(crate) struct Trie {
    core: Core,
    dense: Option<Box<Dense>>,
    dense_bits: usize,
}

impl Trie {
    /// Retained direct rows, generation stamps and metadata above the original hash trie.
    pub(crate) const EXTRA_BYTES: u64 = 1_066_000;

    pub(crate) fn new() -> Self {
        Trie {
            core: Core {
                keys: vec![0; SLOTS].into(),
                children: vec![0; SLOTS].into(),
                first: vec![0u8; usize::from(TABLE_SIZE)].into(),
                next: 0,
                last_slot: 0,
            },
            dense: None,
            dense_bits: 0,
        }
    }

    /// Empties the dictionary for a stream with this clear code: only the single-symbol strings
    /// (the codes below it) remain, and the first entry to define is `clear + 2`.
    pub(crate) fn reset(&mut self, clear: u16) {
        self.dense_bits = if clear <= 128 {
            clear.trailing_zeros() as usize
        } else {
            0
        };
        if self.dense_bits == 0 {
            self.core.keys.fill(0);
        } else {
            let dense = self.dense.get_or_insert_with(|| Box::new(Dense::default()));
            let slots = usize::from(TABLE_SIZE) * usize::from(clear);
            if dense.table.len() < slots {
                dense.table.reserve_exact(slots - dense.table.len());
                dense.table.resize(slots, 0);
            }
            if dense.rows.is_empty() {
                dense.rows.resize(usize::from(TABLE_SIZE), 0);
            }
            if dense.generation == u32::MAX {
                dense.rows.fill(0);
                dense.generation = 1;
            } else {
                dense.generation += 1;
            }
        }
        // Entries of an earlier stream with a smaller clear code were numbered over what are
        // single-symbol codes here.
        for (code, first) in self
            .core
            .first
            .iter_mut()
            .enumerate()
            .take(usize::from(clear))
        {
            *first = code as u8;
        }
        self.core.next = clear + 2;
    }

    /// The number the next defined entry gets; 4096 when the dictionary is full.
    #[cfg(test)]
    pub(crate) fn next_entry(&self) -> u16 {
        self.core.next
    }

    pub(crate) fn is_full(&self) -> bool {
        self.core.next >= TABLE_SIZE
    }

    pub(crate) fn first_of(&self, code: u16) -> u8 {
        self.core.first[usize::from(code)]
    }

    #[inline(always)]
    fn start(key: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) >> 19) as usize
    }

    #[inline(always)]
    pub(crate) fn child<const DIRECT: bool>(&self, parent: u16, symbol: u8) -> Option<u16> {
        if DIRECT {
            debug_assert!(usize::from(symbol) < 1 << self.dense_bits);
            let dense = self.dense.as_ref().expect("initialized by reset");
            if dense.rows[usize::from(parent)] != dense.generation {
                return None;
            }
            let slot = (usize::from(parent) << self.dense_bits) | usize::from(symbol);
            let child = dense.table[slot];
            return (child != 0).then_some(child);
        }
        let key = (u32::from(parent) << 8 | u32::from(symbol)) + 1;
        let mut slot = Self::start(key - 1);
        loop {
            match self.core.keys[slot] {
                0 => return None,
                stored if stored == key => return Some(self.core.children[slot]),
                _ => slot = (slot + 1) & (SLOTS - 1),
            }
        }
    }

    /// Defines the string of `parent` followed by `symbol` as the next entry and returns its
    /// code. The edge must not exist and the dictionary must not be full.
    pub(crate) fn insert<const DIRECT: bool>(&mut self, parent: u16, symbol: u8) -> u16 {
        debug_assert!(!self.is_full() && self.child::<DIRECT>(parent, symbol).is_none());
        if DIRECT {
            let dense = self.dense.as_mut().expect("initialized by reset");
            let row = usize::from(parent);
            let begin = row << self.dense_bits;
            if dense.rows[row] != dense.generation {
                dense.table[begin..begin + (1 << self.dense_bits)].fill(0);
                dense.rows[row] = dense.generation;
            }
            let slot = begin | usize::from(symbol);
            let code = self.core.next;
            dense.table[slot] = code;
            self.core.first[usize::from(code)] = self.core.first[usize::from(parent)];
            self.core.last_slot = slot;
            self.core.next += 1;
            return code;
        }
        let key = (u32::from(parent) << 8 | u32::from(symbol)) + 1;
        let mut slot = Self::start(key - 1);
        while self.core.keys[slot] != 0 {
            slot = (slot + 1) & (SLOTS - 1);
        }
        let code = self.core.next;
        self.core.keys[slot] = key;
        self.core.children[slot] = code;
        self.core.first[usize::from(code)] = self.core.first[usize::from(parent)];
        self.core.last_slot = slot;
        self.core.next += 1;
        code
    }

    /// Takes back the entry `insert` defined last. Nothing may have been inserted since, which
    /// leaves the table exactly as it was before that insert.
    pub(crate) fn pop_last<const DIRECT: bool>(&mut self) {
        if DIRECT {
            let dense = self.dense.as_mut().expect("initialized by reset");
            debug_assert!(dense.table[self.core.last_slot] != 0);
            dense.table[self.core.last_slot] = 0;
        } else {
            debug_assert!(self.core.keys[self.core.last_slot] != 0);
            self.core.keys[self.core.last_slot] = 0;
        }
        self.core.next -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Exercise both storage modes through a single oracle over changing alphabets.
    impl Trie {
        fn child_dynamic(&self, parent: u16, symbol: u8) -> Option<u16> {
            if self.dense_bits == 0 {
                self.child::<false>(parent, symbol)
            } else {
                self.child::<true>(parent, symbol)
            }
        }
        fn insert_dynamic(&mut self, parent: u16, symbol: u8) -> u16 {
            if self.dense_bits == 0 {
                self.insert::<false>(parent, symbol)
            } else {
                self.insert::<true>(parent, symbol)
            }
        }
        fn pop_last_dynamic(&mut self) {
            if self.dense_bits == 0 {
                self.pop_last::<false>()
            } else {
                self.pop_last::<true>()
            }
        }
    }

    #[test]
    fn small_alphabets_match_an_independent_map_across_clears_and_undo() {
        use std::collections::HashMap;
        let mut trie = Trie::new();
        let mut state = 0x23ab_c001_17f2_003du64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u16
        };
        for turn in 0..72 {
            let clear = [4u16, 8, 16, 32, 64, 128, 256, 4, 128][turn % 9];
            if turn % 17 == 0 {
                if let Some(dense) = trie.dense.as_mut() {
                    dense.generation = u32::MAX;
                }
            }
            trie.reset(clear);
            let mut edges = HashMap::new();
            let mut first = vec![0u8; usize::from(TABLE_SIZE)];
            for code in 0..clear {
                first[usize::from(code)] = code as u8;
            }
            while !trie.is_full() {
                let mut parent = random() % trie.next_entry();
                if parent == clear || parent == clear + 1 {
                    parent = 0;
                }
                let symbol = (random() % clear) as u8;
                if edges.contains_key(&(parent, symbol)) {
                    continue;
                }
                let code = trie.next_entry();
                assert_eq!(trie.child_dynamic(parent, symbol), None);
                assert_eq!(trie.insert_dynamic(parent, symbol), code);
                if code.is_multiple_of(7) {
                    trie.pop_last_dynamic();
                    assert_eq!(trie.child_dynamic(parent, symbol), None);
                    assert_eq!(trie.next_entry(), code);
                    assert_eq!(trie.insert_dynamic(parent, symbol), code);
                }
                first[usize::from(code)] = first[usize::from(parent)];
                assert_eq!(trie.first_of(code), first[usize::from(code)]);
                edges.insert((parent, symbol), code);
                assert_eq!(trie.child_dynamic(parent, symbol), Some(code));
            }
            for (&(parent, symbol), &code) in &edges {
                assert_eq!(trie.child_dynamic(parent, symbol), Some(code));
            }
            for _ in 0..256 {
                let parent = random() % TABLE_SIZE;
                let symbol = (random() % clear) as u8;
                assert_eq!(
                    trie.child_dynamic(parent, symbol),
                    edges.get(&(parent, symbol)).copied()
                );
            }
            if let Some(dense) = &trie.dense {
                assert!(
                    dense.table.capacity() * 2
                        + dense.rows.capacity() * 4
                        + std::mem::size_of::<Dense>()
                        + std::mem::size_of::<Trie>()
                        - std::mem::size_of::<Core>()
                        <= Trie::EXTRA_BYTES as usize
                );
            }
        }
    }

    #[test]
    fn entries_are_numbered_from_clear_plus_two() {
        let mut trie = Trie::new();
        trie.reset(4);
        assert_eq!(trie.next_entry(), 6);
        let ab = trie.insert_dynamic(1, 2);
        let abc = trie.insert_dynamic(ab, 3);
        assert_eq!((ab, abc), (6, 7));
        assert_eq!(trie.child_dynamic(1, 2), Some(6));
        assert_eq!(trie.child_dynamic(6, 3), Some(7));
        assert_eq!(trie.child_dynamic(1, 3), None);
        assert_eq!(trie.first_of(abc), 1);
    }

    #[test]
    fn a_stream_with_a_smaller_clear_code_leaves_nothing_behind() {
        let mut trie = Trie::new();
        trie.reset(4);
        let mut parent = 0;
        for _ in 0..200 {
            parent = trie.insert_dynamic(parent, 2);
        }
        trie.reset(256);
        // Code 130 was an entry of the first stream; in this one it is the symbol 130.
        assert_eq!(trie.first_of(130), 130);
    }

    #[test]
    fn pop_restores_the_table() {
        let mut trie = Trie::new();
        trie.reset(4);
        trie.insert_dynamic(0, 1);
        trie.insert_dynamic(1, 1);
        trie.pop_last_dynamic();
        assert_eq!(trie.next_entry(), 7);
        assert_eq!(trie.child_dynamic(1, 1), None);
        assert_eq!(trie.insert_dynamic(1, 2), 7);
        assert_eq!(trie.child_dynamic(0, 1), Some(6));
    }

    #[test]
    fn fills_to_4096_and_resets() {
        let mut trie = Trie::new();
        trie.reset(256);
        let mut parent = 0u16;
        while !trie.is_full() {
            parent = trie.insert_dynamic(parent, 7);
        }
        assert_eq!(trie.next_entry(), 4096);
        trie.reset(256);
        assert_eq!(trie.child_dynamic(0, 7), None);
        assert_eq!(trie.next_entry(), 258);
    }
}
