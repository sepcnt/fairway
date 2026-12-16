//! Build a balanced tree bottom-up from sorted entries.

use core::ops::Range;

use crate::btree::{
    Branch, BranchWord, Children, MAX_CHILDREN, MIN_CHILDREN, Root, Slots, TreeKey, TreeValue,
    branch::gap_midpoint,
    leaf::{Leaf, Mode},
};

impl<K: TreeKey> Root<K> {
    pub(in crate::btree) fn build_ordered<V: TreeValue>(
        len: usize,
        fill: f32,
        entry: impl Fn(usize) -> (K, V),
    ) -> Self {
        Self::build_columns::<V>(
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

    pub(in crate::btree) fn build_set32_biased(words: &[i32], fill: f32) -> Self {
        Self::build_columns::<()>(
            words.len(),
            fill,
            |i| u64::from((words[i] ^ i32::MIN) as u32),
            |mode, first, range| Leaf::from_biased_set32::<K>(mode, first, &words[range]),
        )
    }

    fn build_columns<V: TreeValue>(
        len: usize,
        fill: f32,
        key: impl Fn(usize) -> u64,
        make_leaf: impl Fn(Mode, u64, Range<usize>) -> Leaf,
    ) -> Self {
        let mut leaves = pack_leaves::<K, V>(len, fill, key, make_leaf);
        let Some(first) = leaves.next() else {
            return Self::Empty;
        };
        let Some(second) = leaves.next() else {
            return Self::Leaf(first.2);
        };
        let mut level = make_level(
            [first, second].into_iter().chain(leaves).collect(),
            Children::Leaves,
        );
        while level.len() > 1 {
            level = make_level(level, Children::Branches);
        }
        Self::Branch(level.pop().expect("one root").2)
    }
}

fn pack_leaves<K: TreeKey, V: TreeValue>(
    len: usize,
    fill: f32,
    key: impl Fn(usize) -> u64,
    make_leaf: impl Fn(Mode, u64, Range<usize>) -> Leaf,
) -> impl Iterator<Item = LevelEntry<K::Word, Leaf>> {
    let mut begin = 0;
    let mut previous_max = None;
    let fill = fill.clamp(0.1, 1.0);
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
            Box::new(make_leaf(mode, first, begin..begin + count)),
        );
        previous_max = Some(last);
        begin += count;
        Some(entry)
    })
}

type LevelEntry<W, T> = (W, W, Box<T>);

fn make_level<K: TreeKey, T>(
    items: Vec<LevelEntry<K::Word, T>>,
    wrap: impl Fn(Slots<T>) -> Children<K>,
) -> Vec<LevelEntry<K::Word, Branch<K>>> {
    let mut remaining = items.len();
    let groups = remaining.div_ceil(MAX_CHILDREN);
    let mut items = items.into_iter();
    (0..groups)
        .map(|_| {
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
                Box::new(Branch {
                    separators,
                    children: wrap(slots),
                    len,
                    minimum,
                }),
            )
        })
        .collect()
}
