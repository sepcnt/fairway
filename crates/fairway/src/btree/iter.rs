//! Collection adapters. Packed keys are decoded by value, not borrowed.
use super::{
    BTreeMap, BTreeSet, Branch, Children, Iter, Leaf, Root, SetIter, TreeKey, TreeValue,
    paths::Paths,
};
use core::{fmt, iter::FusedIterator, marker::PhantomData};
use std::alloc::Allocator;
use std::collections::{BTreeMap as StdMap, BTreeSet as StdSet};

// std iterators already provide unique keys in order. Buffer once so the
// leaf packer can look ahead to choose each column's encoding.
impl<K: TreeKey, V: TreeValue> BTreeMap<K, V> {
    fn from_std_iter(iter: impl Iterator<Item = (K, V)>) -> Self {
        let rows: Vec<_> = iter.collect();
        Self::from_ordered(std::alloc::Global, rows.len(), 1.0, |i| rows[i])
    }
}

impl<K: TreeKey, V: TreeValue> From<StdMap<K, V>> for BTreeMap<K, V> {
    fn from(map: StdMap<K, V>) -> Self {
        Self::from_std_iter(map.into_iter())
    }
}

impl<K: TreeKey, V: TreeValue> From<&StdMap<K, V>> for BTreeMap<K, V> {
    fn from(map: &StdMap<K, V>) -> Self {
        Self::from_std_iter(map.iter().map(|(&k, &v)| (k, v)))
    }
}

// Drive the packed iterator's leaf-wise fold instead of decoding one
// row per next(). std can reuse this Vec when bulk-building its tree.
fn unpack<T, C: FromIterator<T>>(iter: impl ExactSizeIterator<Item = T>) -> C {
    let mut rows = Vec::with_capacity(iter.len());
    iter.for_each(|row| rows.push(row));
    rows.into_iter().collect()
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> From<BTreeMap<K, V, A>> for StdMap<K, V> {
    fn from(map: BTreeMap<K, V, A>) -> Self {
        unpack(map.into_iter())
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> From<&BTreeMap<K, V, A>> for StdMap<K, V> {
    fn from(map: &BTreeMap<K, V, A>) -> Self {
        unpack(map.iter().map(|(k, &v)| (k, v)))
    }
}

impl<K: TreeKey> BTreeSet<K> {
    fn from_std_iter(iter: impl Iterator<Item = K>) -> Self {
        let keys: Vec<_> = iter.collect();
        Self(BTreeMap::from_ordered(
            std::alloc::Global,
            keys.len(),
            1.0,
            |i| (keys[i], ()),
        ))
    }
}

impl<K: TreeKey> From<StdSet<K>> for BTreeSet<K> {
    fn from(set: StdSet<K>) -> Self {
        Self::from_std_iter(set.into_iter())
    }
}

impl<K: TreeKey> From<&StdSet<K>> for BTreeSet<K> {
    fn from(set: &StdSet<K>) -> Self {
        Self::from_std_iter(set.iter().copied())
    }
}

impl<K: TreeKey, A: Allocator + Clone> From<BTreeSet<K, A>> for StdSet<K> {
    fn from(set: BTreeSet<K, A>) -> Self {
        unpack(set.into_iter())
    }
}

impl<K: TreeKey, A: Allocator + Clone> From<&BTreeSet<K, A>> for StdSet<K> {
    fn from(set: &BTreeSet<K, A>) -> Self {
        // A full fold needs no refill buffer for individual next() calls.
        unpack(set.0.keys())
    }
}

impl<K: TreeKey, V: TreeValue, const N: usize> From<[(K, V); N]> for BTreeMap<K, V> {
    fn from(entries: [(K, V); N]) -> Self {
        Self::build(&entries)
    }
}
impl<K: TreeKey, const N: usize> From<[K; N]> for BTreeSet<K> {
    fn from(keys: [K; N]) -> Self {
        Self::build(&keys)
    }
}

impl<K: TreeKey, V: TreeValue> FromIterator<(K, V)> for BTreeMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Self::build(&iter.into_iter().collect::<Vec<_>>())
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Extend<(K, V)> for BTreeMap<K, V, A> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        if self.is_empty() {
            let rows = crate::collect_in(iter, self.allocator().clone());
            *self = Self::build_in(&rows, self.allocator().clone());
            return;
        }
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}
// Fairway iterators decode keys by value; std maps borrow both fields.
impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Extend<(K, &'a V)> for BTreeMap<K, V, A> {
    fn extend<I: IntoIterator<Item = (K, &'a V)>>(&mut self, iter: I) {
        self.extend(iter.into_iter().map(|(k, &v)| (k, v)));
    }
}
impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Extend<(&'a K, &'a V)>
    for BTreeMap<K, V, A>
{
    fn extend<I: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: I) {
        self.extend(iter.into_iter().map(|(&k, &v)| (k, v)));
    }
}
impl<'a, K: TreeKey, A: Allocator + Clone> Extend<&'a K> for BTreeSet<K, A> {
    fn extend<I: IntoIterator<Item = &'a K>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

impl<K: TreeKey> FromIterator<K> for BTreeSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        Self::build(&iter.into_iter().collect::<Vec<_>>())
    }
}
impl<K: TreeKey, A: Allocator + Clone> Extend<K> for BTreeSet<K, A> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        if self.is_empty() {
            let rows = crate::collect_in(iter, self.allocator().clone());
            *self = Self::build_in(&rows, self.allocator().clone());
            return;
        }
        for k in iter {
            self.insert(k);
        }
    }
}
impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> IntoIterator for &'a BTreeMap<K, V, A> {
    type Item = (K, &'a V);
    type IntoIter = Iter<'a, K, V, A>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<'a, K: TreeKey, A: Allocator + Clone> IntoIterator for &'a BTreeSet<K, A> {
    type Item = K;
    type IntoIter = SetIter<'a, K, A>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

struct Frame<K: TreeKey, A: Allocator + Clone> {
    branch: Box<Branch<K, A>, A>,
    first: usize,
}

/// Consuming traversal. Retain just the branches on the two paths and
/// detach one child at a time. Unvisited subtrees stay packed.
pub struct IntoIter<K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    nodes: Option<Paths<Frame<K, A>, A>>,
    // A partially consumed leaf stays at its end until the two walks meet.
    ends: [Option<Box<Leaf, A>>; 2],
    used: [usize; 2],
    remaining: usize,
    marker: PhantomData<V>,
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for IntoIter<K, V, A> {
    fn default() -> Self {
        Self {
            nodes: None,
            ends: [None, None],
            used: [0; 2],
            remaining: 0,
            marker: PhantomData,
        }
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> IntoIterator for BTreeMap<K, V, A> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V, A>;
    fn into_iter(self) -> Self::IntoIter {
        let mut ends = [None, None];
        let nodes = match self.root {
            Root::Empty => None,
            Root::Leaf(leaf) => {
                ends[0] = Some(leaf);
                None
            }
            Root::Branch(branch) => {
                let mut front = Vec::new_in(self.alloc);
                front.push(Frame { branch, first: 0 });
                Some(Paths(front))
            }
        };
        IntoIter {
            nodes,
            ends,
            used: [0; 2],
            remaining: self.len,
            marker: PhantomData,
        }
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> IntoIter<K, V, A> {
    pub(super) fn debug_items<T: fmt::Debug>(
        &self,
        f: &mut fmt::Formatter<'_>,
        mut project: impl FnMut((K, V)) -> T,
    ) -> fmt::Result {
        let mut list = f.debug_list();
        let mut skip = self.used[0];
        let mut remaining = self.remaining;
        let mut visit = |leaf: &Leaf| {
            let len = (leaf.len() - skip).min(remaining);
            list.entries((skip..skip + len).map(|i| project(leaf.entry(i))));
            remaining -= len;
            skip = 0;
        };
        if let Some(front) = &self.ends[0] {
            visit(front);
        }
        if let Some(nodes) = &self.nodes {
            for frame in nodes.iter() {
                frame.branch.visit_leaves(&mut visit);
            }
        }
        if let Some(back) = &self.ends[1] {
            visit(back);
        }
        list.finish()
    }

    // Expand the next subtree only when the caller needs another leaf.
    fn open<const BACK: bool>(&mut self) -> Option<Box<Leaf, A>> {
        if let Some(nodes) = &mut self.nodes {
            while let Some(Frame { branch, first }) = nodes.edge::<BACK>() {
                if *first == branch.len {
                    nodes.discard::<BACK>();
                    continue;
                }
                let slot = if BACK {
                    branch.len -= 1;
                    branch.len
                } else {
                    *first += 1;
                    *first - 1
                };
                match &mut branch.children {
                    Children::Leaves(slots) => return slots[slot].take(),
                    Children::Branches(slots) => {
                        let branch = slots[slot].take().unwrap();
                        nodes.push::<BACK>(Frame { branch, first: 0 });
                    }
                }
            }
        }
        // Both walks now share the last partially consumed leaf.
        self.ends[usize::from(!BACK)].take()
    }

    #[inline(always)]
    fn pop<const BACK: bool>(&mut self) -> Option<(K, V)> {
        let side = usize::from(BACK);
        if self.ends[side].is_none() {
            self.ends[side] = self.open::<BACK>();
        }
        let leaf = self.ends[side].as_ref()?;
        let used = &mut self.used[side];
        let slot = if BACK { leaf.len() - 1 - *used } else { *used };
        let item = leaf.entry(slot);
        *used += 1;
        self.remaining -= 1;
        if *used == leaf.len() || self.remaining == 0 {
            self.ends[side] = None;
            *used = 0;
        }
        Some(item)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for IntoIter<K, V, A> {
    type Item = (K, V);
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        self.pop::<false>()
    }
    fn count(self) -> usize {
        self.remaining
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }

    // Only the front and back leaves can be partially consumed. The
    // remaining count also caps the final run when both ends meet.
    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(mut self, mut acc: B, mut f: F) -> B {
        let mut lo = self.used[0];
        let mut next = self.ends[0].take().or_else(|| self.open::<false>());
        while let Some(leaf) = next {
            let n = (leaf.len() - lo).min(self.remaining);
            let slots = lo..lo + n;
            let values = &leaf.value_column::<K, V>()[slots.clone()];
            acc = leaf
                .walk_keys()
                .fold_keys::<K, _, _>(slots, values, acc, |a, k, &v| f(a, (k, v)));
            self.remaining -= n;
            next = self.open::<false>();
            lo = 0;
        }
        acc
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for IntoIter<K, V, A> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.pop::<true>()
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> ExactSizeIterator for IntoIter<K, V, A> {}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> FusedIterator for IntoIter<K, V, A> {}

impl<K: TreeKey, A: Allocator + Clone> IntoIterator for BTreeSet<K, A> {
    type Item = K;
    type IntoIter = super::btree_set::IntoIter<K, A>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_keys()
    }
}
