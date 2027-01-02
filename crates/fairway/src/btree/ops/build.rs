//! Build a balanced tree bottom-up from sorted entries.

use core::ops::Range;
use std::alloc::Allocator;

use crate::btree::{
    Branch, BranchWord, Children, MAX_CHILDREN, MIN_CHILDREN, Root, Slots, TreeKey, TreeValue,
    branch::gap_midpoint,
    leaf::{Leaf, Mode},
};

impl<K: TreeKey, A: Allocator + Clone> Root<K, A> {
    pub(in crate::btree) fn build_ordered<V: TreeValue>(
        alloc: &A,
        len: usize,
        fill: f32,
        entry: impl Fn(usize) -> (K, V),
    ) -> Self {
        Self::build_columns::<V>(
            alloc,
            len,
            fill,
            |i| entry(i).0.storage(),
            |mode, first, range| {
                Leaf::from_entries::<K, V>(
                    mode,
                    first,
                    range.map(|i| {
                        let (key, value) = entry(i);
                        (key.storage(), value)
                    }),
                )
            },
        )
    }

    // Sorted words contain the key in the high half and the input index
    // in the low half. Gather several leaves' values at once so independent
    // loads can overlap, without allocating another input-sized column.
    pub(in crate::btree) fn build_indexed<V: TreeValue>(
        alloc: &A,
        ordered: &[i64],
        fill: f32,
        value: impl Fn(usize) -> V,
    ) -> Self {
        let key = |word: i64| ((word ^ i64::MIN) as u64 >> 32) as u32;
        // One key takes at least a byte, so any leaf fits in this window.
        let mut buffer = [V::default(); crate::btree::leaf::MAX_LEAF];
        let mut window = 0..0;
        Self::build_columns::<V>(
            alloc,
            ordered.len(),
            fill,
            |i| u64::from(key(ordered[i])),
            |mode, first, range| {
                if range.end > window.end {
                    window = range.start..(range.start + buffer.len()).min(ordered.len());
                    for (dst, &word) in buffer.iter_mut().zip(&ordered[window.clone()]) {
                        *dst = value(word as u32 as usize);
                    }
                }
                let offset = range.start - window.start;
                let values = &buffer[offset..offset + range.len()];
                let keys = ordered[range].iter().map(|&word| key(word));
                Leaf::from_words32::<K, V>(mode, first, keys, values)
            },
        )
    }

    pub(in crate::btree) fn build_set32_biased(alloc: &A, words: &[i32], fill: f32) -> Self {
        Self::build_columns::<()>(
            alloc,
            words.len(),
            fill,
            |i| u64::from((words[i] ^ i32::MIN) as u32),
            |mode, first, range| {
                Leaf::from_words32::<K, ()>(
                    mode,
                    first,
                    words[range].iter().map(|&x| (x ^ i32::MIN) as u32),
                    &[],
                )
            },
        )
    }

    fn build_columns<V: TreeValue>(
        alloc: &A,
        len: usize,
        fill: f32,
        key: impl Fn(usize) -> u64,
        make_leaf: impl FnMut(Mode, u64, Range<usize>) -> Leaf,
    ) -> Self {
        let mut leaves = pack_leaves::<K, V, _>(alloc, len, fill, key, make_leaf);
        let Some(first) = leaves.next() else {
            return Self::Empty;
        };
        let Some(second) = leaves.next() else {
            return Self::Leaf(first.2);
        };
        // The first packed leaf estimates the fanout. Later leaves may use
        // a different encoding, so keep growing normally if the estimate is low.
        let mut level = Vec::with_capacity_in(len.div_ceil(first.2.len()), alloc.clone());
        level.extend([first, second]);
        level.extend(leaves);
        Self::from_level(level)
    }

    pub(super) fn from_level(leaves: Level<K::Word, Leaf, A>) -> Self {
        let mut level = make_level(leaves, Children::Leaves);
        while level.len() > 1 {
            level = make_level(level, Children::Branches);
        }
        Self::Branch(level.pop().expect("one root").2)
    }
}

fn pack_leaves<K: TreeKey, V: TreeValue, A: Allocator + Clone>(
    alloc: &A,
    len: usize,
    fill: f32,
    key: impl Fn(usize) -> u64,
    mut make_leaf: impl FnMut(Mode, u64, Range<usize>) -> Leaf,
) -> impl Iterator<Item = LevelEntry<K::Word, Leaf, A>> {
    let mut begin = 0;
    let mut previous_max = None;
    // Highway treats NaN as the default, not as a one-entry leaf.
    let fill = if fill.is_nan() {
        1.0
    } else {
        fill.clamp(0.1, 1.0)
    };
    let mode32 = if K::WIDTH == 4 {
        Mode::Raw32
    } else {
        Mode::Offset32
    };
    let modes = [Mode::Offset8, Mode::Offset16, mode32, Mode::Raw64];
    let capacity = modes.map(|mode| {
        let n = mode.capacity::<K, V>();
        let n = if mode == Mode::Offset8 { n.min(256) } else { n };
        ((n as f32 * fill) as usize).max(1)
    });
    core::iter::from_fn(move || {
        if begin == len {
            return None;
        }
        let first = key(begin);
        let left = len - begin;
        let (mode, count, last) = modes
            .into_iter()
            .zip(capacity)
            .find_map(|(mode, limit)| {
                let count = limit.min(left);
                let last = key(begin + count - 1);
                (mode.is_raw_mode() || Mode::choose::<K>(first, last) <= mode)
                    .then_some((mode, count, last))
            })
            .expect("raw keys always fit a leaf");
        let entry = (
            K::Word::narrow(first),
            K::Word::narrow(previous_max.map_or(first, |max| gap_midpoint(max, first))),
            Box::new_in(make_leaf(mode, first, begin..begin + count), alloc.clone()),
        );
        previous_max = Some(last);
        begin += count;
        Some(entry)
    })
}

type LevelEntry<W, T, A> = (W, W, Box<T, A>);
pub(super) type Level<W, T, A> = Vec<LevelEntry<W, T, A>, A>;

fn make_level<K: TreeKey, T, A: Allocator + Clone>(
    items: Level<K::Word, T, A>,
    wrap: impl Fn(Slots<T, A>) -> Children<K, A>,
) -> Level<K::Word, Branch<K, A>, A> {
    let mut remaining = items.len();
    let groups = remaining.div_ceil(MAX_CHILDREN);
    let alloc = items.allocator().clone();
    let mut items = items.into_iter();
    crate::collect_in(
        (0..groups).map(|_| {
            // Pack full branches until the final pair would leave fewer
            // than MIN_CHILDREN in the last branch, as in the pinned builder.
            let len = if (MAX_CHILDREN + 1..MAX_CHILDREN + MIN_CHILDREN).contains(&remaining) {
                remaining / 2
            } else {
                remaining.min(MAX_CHILDREN)
            };
            remaining -= len;
            let mut slots = core::array::from_fn(|_| None);
            let mut separators = [K::Word::MAX; MAX_CHILDREN - 1];
            let (minimum, _, first) = items.next().expect("nonempty group");
            slots[0] = Some(first);
            for ((fence, dst), (_, key, child)) in separators
                .iter_mut()
                .zip(&mut slots[1..len])
                .zip(&mut items)
            {
                *fence = key;
                *dst = Some(child);
            }
            (
                minimum,
                minimum,
                Box::new_in(
                    Branch {
                        separators,
                        children: wrap(slots),
                        len,
                        minimum,
                    },
                    alloc.clone(),
                ),
            )
        }),
        alloc.clone(),
    )
}
