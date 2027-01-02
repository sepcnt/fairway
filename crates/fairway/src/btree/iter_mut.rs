//! Mutable traversal by disjoint siblings. Only the two edge leaves
//! can have been partially consumed.
use super::{
    BTreeMap, Branch, Children, Leaf, Root, TreeKey, TreeValue, leaf::KeyColumn, paths::Paths,
};
use core::{
    fmt,
    iter::FusedIterator,
    ops::{Bound, RangeBounds},
    slice,
};
use std::alloc::Allocator;

type Siblings<'a, T, A> = &'a mut [Option<Box<T, A>>];

enum Pending<'a, K: TreeKey, A: Allocator + Clone> {
    Branches(Siblings<'a, Branch<K, A>, A>),
    Leaves(Siblings<'a, Leaf, A>),
}

fn take<'a, T, const BACK: bool, A: Allocator + Clone>(
    slots: &mut Siblings<'a, T, A>,
) -> Option<&'a mut T> {
    let slot = if BACK {
        slots.split_off_last_mut()?
    } else {
        slots.split_off_first_mut()?
    };
    slot.as_deref_mut()
}

// Keep one slice per level rather than queuing a pointer for every sibling.
fn open<'a, K: TreeKey, const BACK: bool, A: Allocator + Clone>(
    pending: &mut Option<Paths<Pending<'a, K, A>, A>>,
) -> Option<&'a mut Leaf> {
    let pending = pending.as_mut()?;
    loop {
        let next = match pending.edge::<BACK>()? {
            Pending::Leaves(slots) => {
                if let Some(leaf) = take::<_, BACK, _>(slots) {
                    return Some(leaf);
                }
                None
            }
            Pending::Branches(slots) => take::<_, BACK, _>(slots).map(Pending::children),
        };
        if let Some(next) = next {
            pending.push::<BACK>(next);
        } else {
            pending.discard::<BACK>();
        }
    }
}

impl<'a, K: TreeKey, A: Allocator + Clone> Pending<'a, K, A> {
    fn children(branch: &'a mut Branch<K, A>) -> Self {
        match &mut branch.children {
            Children::Branches(slots) => Self::Branches(&mut slots[..branch.len]),
            Children::Leaves(slots) => Self::Leaves(&mut slots[..branch.len]),
        }
    }

    // A fold can consume the remaining spans directly, without pushing
    // a frame or checking the traversal direction at every leaf.
    fn fold_leaves<B>(self, mut acc: B, f: &mut impl FnMut(B, &'a mut Leaf) -> B) -> B {
        match self {
            Self::Leaves(slots) => {
                for leaf in slots.iter_mut().flatten() {
                    acc = f(acc, leaf);
                }
            }
            Self::Branches(slots) => {
                for branch in slots.iter_mut().flatten() {
                    acc = Self::children(branch).fold_leaves(acc, f);
                }
            }
        }
        acc
    }

    // Descend only the boundary paths. A middle span can be traversed
    // later in either direction, without testing another key against bounds.
    fn cover(
        queue: &mut Vec<Self, A>,
        branch: &'a mut Branch<K, A>,
        lo: Option<u64>,
        hi: Option<u64>,
    ) {
        let left = lo.map_or(0, |k| branch.rank(k));
        let right = hi.map_or(branch.len - 1, |k| branch.rank(k));
        match &mut branch.children {
            Children::Leaves(slots) => queue.push(Self::Leaves(&mut slots[left..=right])),
            Children::Branches(slots) => {
                let mut span = &mut slots[left..=right];
                if left == right {
                    return Self::cover(queue, span[0].as_deref_mut().unwrap(), lo, hi);
                }
                // Stack order: leave the lowest keys on top.
                let first = lo.and_then(|_| take::<_, false, _>(&mut span));
                if let Some(last) = hi.and_then(|_| take::<_, true, _>(&mut span)) {
                    Self::cover(queue, last, None, hi);
                }
                if !span.is_empty() {
                    queue.push(Self::Branches(span));
                }
                if let Some(first) = first {
                    Self::cover(queue, first, lo, None);
                }
            }
        }
    }
}

struct Run<'a, V> {
    keys: KeyColumn<'a>,
    end: usize,
    values: slice::IterMut<'a, V>,
}

impl<'a, V: TreeValue> Run<'a, V> {
    fn empty() -> Self {
        Self {
            keys: KeyColumn::empty(),
            end: 0,
            values: slice::IterMut::default(),
        }
    }

    #[inline]
    fn new<K: TreeKey>(leaf: &'a mut Leaf, lo: Bound<u64>, hi: Bound<u64>) -> Self {
        let start = match lo {
            Bound::Included(k) => leaf.bound(k, false),
            Bound::Excluded(k) => leaf.bound(k, true),
            Bound::Unbounded => 0,
        };
        let end = match hi {
            Bound::Included(k) => leaf.bound(k, true),
            Bound::Excluded(k) => leaf.bound(k, false),
            Bound::Unbounded => leaf.len(),
        };
        let (keys, values) = leaf.columns_mut::<K, V>();
        Self {
            keys,
            end,
            values: values[start..end].iter_mut(),
        }
    }

    #[inline(always)]
    fn pop<K: TreeKey, const BACK: bool>(&mut self) -> Option<(K, &'a mut V)> {
        // Only reverse steps move the end. The slice cursor gives the
        // forward slot without maintaining a second per-item counter.
        let (slot, value) = if BACK {
            let value = self.values.next_back()?;
            self.end -= 1;
            (self.end, value)
        } else {
            let slot = self.end - self.values.len();
            (slot, self.values.next()?)
        };
        Some((K::from_storage(self.keys.at(slot)), value))
    }
}

/// Mutable traversal in key order. Keys are decoded by value; only the
/// associated values can be modified.
pub struct IterMut<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    inner: RangeMut<'a, K, V, A>,
    // Entries in unopened leaves; charge a whole leaf at a time.
    middle: usize,
}

/// A double-ended mutable view of the entries in a key range.
pub struct RangeMut<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    pending: Option<Paths<Pending<'a, K, A>, A>>,
    front: Run<'a, V>,
    back: Run<'a, V>,
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for RangeMut<'_, K, V, A> {
    fn default() -> Self {
        Self {
            pending: None,
            front: Run::empty(),
            back: Run::empty(),
        }
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for IterMut<'_, K, V, A> {
    fn default() -> Self {
        Self {
            inner: RangeMut::default(),
            middle: 0,
        }
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for ValuesMut<'_, K, V, A> {
    fn default() -> Self {
        Self(IterMut::default())
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    /// Visit decoded keys and mutable values in ascending key order.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut m = BTreeMap::from([(3u32, 2u64), (1, 4)]);
    /// for (key, value) in &mut m {
    ///     *value += u64::from(key);
    /// }
    /// assert!(m.into_values().eq([5, 5]));
    /// ```
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V, A> {
        let remaining = self.len;
        let inner = self.range_mut(..);
        IterMut {
            middle: remaining - inner.front.values.len(),
            inner,
        }
    }

    /// Mutably borrow values in ascending key order.
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V, A> {
        ValuesMut(self.iter_mut())
    }

    /// Borrow values mutably in a key range, in ascending key order.
    /// Panics for reversed bounds or equal, doubly excluded bounds.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut m = BTreeMap::from([(1u32, 10), (2, 20), (4, 40)]);
    /// for (_, value) in m.range_mut(2..=3) {
    ///     *value += 1;
    /// }
    /// assert!(m.into_values().eq([10, 21, 40]));
    /// ```
    pub fn range_mut(&mut self, bounds: impl RangeBounds<K>) -> RangeMut<'_, K, V, A> {
        use Bound::Unbounded;
        let (lo, hi) = super::map::range_bounds(bounds);
        let (lo, hi) = (lo.map(TreeKey::storage), hi.map(TreeKey::storage));
        let mut pending = None;
        let mut front = Run::empty();
        let mut back = Run::empty();
        match (&mut self.root, lo, hi) {
            (Root::Empty, _, _) => {}
            (Root::Leaf(leaf), lo, hi) => front = Run::new::<K>(leaf, lo, hi),
            (Root::Branch(branch), Unbounded, Unbounded) => {
                let mut frames = Vec::new_in(self.alloc.clone());
                frames.push(Pending::children(branch));
                pending = Some(Paths(frames));
            }
            (Root::Branch(branch), lo, hi) => {
                let key = |b| match b {
                    Bound::Included(k) | Bound::Excluded(k) => Some(k),
                    Unbounded => None,
                };
                let mut frames = Vec::new_in(self.alloc.clone());
                Pending::cover(&mut frames, branch, key(lo), key(hi));
                pending = Some(Paths(frames));
                let first = open::<K, false, _>(&mut pending).unwrap();
                if let Some(last) = open::<K, true, _>(&mut pending) {
                    front = Run::new::<K>(first, lo, Unbounded);
                    back = Run::new::<K>(last, Unbounded, hi);
                } else {
                    front = Run::new::<K>(first, lo, hi);
                }
            }
        }
        RangeMut {
            pending,
            front,
            back,
        }
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> IntoIterator
    for &'a mut BTreeMap<K, V, A>
{
    type Item = (K, &'a mut V);
    type IntoIter = IterMut<'a, K, V, A>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> RangeMut<'a, K, V, A> {
    #[inline(always)]
    fn fold_runs<B>(self, init: B, mut visit: impl FnMut(B, usize, Run<'a, V>) -> B) -> B {
        // Only the edge runs can have consumed a prefix.
        let mut acc = visit(init, self.front.end - self.front.values.len(), self.front);
        if let Some(Paths(frames)) = self.pending {
            for span in frames.into_iter().rev() {
                acc = span.fold_leaves(acc, &mut |acc, leaf| {
                    visit(
                        acc,
                        0,
                        Run::new::<K>(leaf, Bound::Unbounded, Bound::Unbounded),
                    )
                });
            }
        }
        visit(acc, self.back.end - self.back.values.len(), self.back)
    }

    #[inline(always)]
    fn pop<const BACK: bool, T>(
        &mut self,
        claim: impl FnOnce(usize),
        next: impl FnOnce(&mut Run<'a, V>) -> Option<T>,
    ) -> Option<T> {
        let (here, other) = if BACK {
            (&mut self.back, &mut self.front)
        } else {
            (&mut self.front, &mut self.back)
        };
        if here.values.len() == 0 {
            let Some(leaf) = open::<K, BACK, _>(&mut self.pending) else {
                return next(other);
            };
            claim(leaf.len());
            *here = Run::new::<K>(leaf, Bound::Unbounded, Bound::Unbounded);
        }
        next(here)
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for RangeMut<'a, K, V, A> {
    type Item = (K, &'a mut V);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.pop::<false, _>(|_| {}, Run::pop::<K, false>)
    }
    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, mut f: F) -> B {
        self.fold_runs(init, |acc, start, run| {
            run.keys.fold_mut(start, run.values, acc, &mut f)
        })
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for RangeMut<'_, K, V, A> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.pop::<true, _>(|_| {}, Run::pop::<K, true>)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> FusedIterator for RangeMut<'_, K, V, A> {}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> IterMut<'a, K, V, A> {
    #[inline(always)]
    fn pop<const BACK: bool, T>(
        &mut self,
        next: impl FnOnce(&mut Run<'a, V>) -> Option<T>,
    ) -> Option<T> {
        self.inner.pop::<BACK, T>(|n| self.middle -= n, next)
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for IterMut<'a, K, V, A> {
    type Item = (K, &'a mut V);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.pop::<false, _>(Run::pop::<K, false>)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.middle + self.inner.front.values.len() + self.inner.back.values.len();
        (n, Some(n))
    }
    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
        self.inner.fold(init, f)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for IterMut<'_, K, V, A> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.pop::<true, _>(Run::pop::<K, true>)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> ExactSizeIterator for IterMut<'_, K, V, A> {}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> FusedIterator for IterMut<'_, K, V, A> {}

/// Mutable values in ascending key order, without decoding keys.
pub struct ValuesMut<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global>(
    IterMut<'a, K, V, A>,
);

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for ValuesMut<'a, K, V, A> {
    type Item = &'a mut V;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.pop::<false, _>(|run| run.values.next())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, mut f: F) -> B {
        self.0
            .inner
            .fold_runs(init, |acc, _, run| run.values.fold(acc, &mut f))
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator
    for ValuesMut<'_, K, V, A>
{
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.pop::<true, _>(|run| run.values.next_back())
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> ExactSizeIterator for ValuesMut<'_, K, V, A> {}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> FusedIterator for ValuesMut<'_, K, V, A> {}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> RangeMut<'_, K, V, A> {
    fn debug_items<T: fmt::Debug>(
        &self,
        f: &mut fmt::Formatter<'_>,
        project: impl Fn((K, V)) -> T,
    ) -> fmt::Result {
        let mut list = f.debug_list();
        let run = |run: &Run<'_, V>, list: &mut fmt::DebugList<'_, '_>| {
            let values = run.values.as_slice();
            let start = run.end - values.len();
            list.entries(
                values
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| project((K::from_storage(run.keys.at(start + i)), v))),
            );
        };
        run(&self.front, &mut list);
        let mut visit = |leaf: &Leaf| {
            list.entries((0..leaf.len()).map(|i| project(leaf.entry(i))));
        };
        for group in self.pending.iter().flat_map(Paths::iter) {
            match group {
                Pending::Leaves(slots) => slots.iter().flatten().for_each(|leaf| visit(leaf)),
                Pending::Branches(slots) => slots
                    .iter()
                    .flatten()
                    .for_each(|b| b.visit_leaves(&mut visit)),
            }
        }
        run(&self.back, &mut list);
        list.finish()
    }
}

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for RangeMut<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.debug_items(f, |row| row)
    }
}
impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for IterMut<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}
impl<K: TreeKey, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for ValuesMut<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.inner.debug_items(f, |(_, v)| v)
    }
}
