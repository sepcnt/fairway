//! Ordered extraction through the same repair path as a point deletion.
use super::{
    BTreeMap, BTreeSet, BranchWord, Children, Leaf, Root, TreeKey, TreeValue, leaf::MAX_SET_KEYS,
};
use core::{
    fmt,
    iter::FusedIterator,
    ops::{Bound, RangeBounds},
};
use std::alloc::Allocator;

/// A lazy, ascending drain of the matching entries in a key range.
///
/// Dropping this iterator leaves unvisited entries untouched.
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct ExtractIf<'a, K: TreeKey, V: TreeValue, R, F, A: Allocator + Clone = std::alloc::Global>
{
    drain: Drain<'a, K, V, F, A>,
    // Bounds are normalized once, but the iterator owns the range until drop.
    _range: R,
}

/// A lazy, ascending drain of the matching keys in a set range.
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct SetExtractIf<'a, K: TreeKey, R, F, A: Allocator + Clone = std::alloc::Global> {
    drain: Drain<'a, K, (), KeysOnly<F>, A>,
    _range: R,
}

// Store the predicate next to the current run. No separate closure
// pointer has to be threaded through the extraction loop.
struct KeysOnly<F>(F);

trait Predicate<K, V> {
    fn test(&mut self, key: &K, value: &mut V) -> bool;
}
impl<K, V, F: FnMut(&K, &mut V) -> bool> Predicate<K, V> for F {
    #[inline]
    fn test(&mut self, key: &K, value: &mut V) -> bool {
        self(key, value)
    }
}
impl<K, F: FnMut(&K) -> bool> Predicate<K, ()> for KeysOnly<F> {
    #[inline]
    fn test(&mut self, key: &K, _: &mut ()) -> bool {
        (self.0)(key)
    }
}

struct Drain<'a, K: TreeKey, V: TreeValue, F, A: Allocator + Clone> {
    map: &'a mut BTreeMap<K, V, A>,
    start: Option<u64>,
    active: Option<Leaf>,
    scan: Scan<F>,
}

struct Scan<F> {
    pred: F,
    first: u64,
    end: u64,
    slot: usize,
    limit: usize,
    removed: usize,
    keep: [bool; MAX_SET_KEYS],
}

impl<F> Scan<F> {
    #[inline(always)]
    fn finish(&mut self, len: usize) -> usize {
        self.keep[..len].fill(true);
        core::mem::take(&mut self.removed)
    }

    #[inline]
    fn seek(&mut self, leaf: &Leaf, start: u64, full_end: bool) {
        self.first = leaf.first_key();
        self.slot = if start <= self.first {
            0
        } else {
            leaf.bound(start, false)
        };
        self.limit = if full_end {
            leaf.len()
        } else {
            leaf.bound(self.end, true)
        };
    }

    #[inline(always)]
    fn next<K: TreeKey, V: TreeValue>(&mut self, leaf: &mut Leaf) -> Option<(K, V)>
    where
        F: Predicate<K, V>,
    {
        let (keys, values) = leaf.columns_mut::<K, V>();
        for (i, value) in values[..self.limit].iter_mut().enumerate().skip(self.slot) {
            let key = K::from_storage(keys.at(i));
            self.slot = i + 1;
            if self.pred.test(&key, value) {
                self.keep[i] = false;
                self.removed += 1;
                return Some((key, *value));
            }
        }
        None
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    /// Visit a range in order and remove only entries for which `pred` returns true.
    /// Value edits are retained even when an entry stays in the map. A panic
    /// in the predicate leaves the current entry in place.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut m = BTreeMap::from([(1u32, 1), (2, 2), (3, 3), (4, 4)]);
    /// let mut it = m.extract_if(2.., |&k, v| {
    ///     *v *= 10;
    ///     k % 2 != 0
    /// });
    /// assert_eq!(it.next(), Some((3, 30)));
    /// drop(it);
    /// assert!(m.into_iter().eq([(1, 1), (2, 20), (4, 4)]));
    /// ```
    pub fn extract_if<F, R>(&mut self, range: R, pred: F) -> ExtractIf<'_, K, V, R, F, A>
    where
        R: RangeBounds<K>,
        F: FnMut(&K, &mut V) -> bool,
    {
        ExtractIf {
            drain: Drain::new(self, &range, pred),
            _range: range,
        }
    }
}

impl<'a, K: TreeKey, V: TreeValue, F, A: Allocator + Clone> Drain<'a, K, V, F, A> {
    fn new(map: &'a mut BTreeMap<K, V, A>, range: &impl RangeBounds<K>, pred: F) -> Self {
        // Normalize to the inclusive, order-preserving storage domain.
        let start = match range.start_bound() {
            Bound::Unbounded => Some(0),
            Bound::Included(k) => Some(k.storage()),
            Bound::Excluded(k) => k.storage().checked_add(1),
        };
        let end = match range.end_bound() {
            Bound::Unbounded => Some(K::Word::MAX.expand()),
            Bound::Included(k) => Some(k.storage()),
            Bound::Excluded(k) => k.storage().checked_sub(1),
        };
        Self {
            map,
            start: start.filter(|&lo| end.is_some_and(|hi| lo <= hi)),
            active: None,
            scan: Scan {
                pred,
                first: 0,
                end: end.unwrap_or_default(),
                slot: 0,
                limit: 0,
                removed: 0,
                keep: [true; MAX_SET_KEYS],
            },
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> BTreeSet<K, A> {
    /// Remove and yield matching keys in ascending order as the iterator advances.
    ///
    /// ```
    /// use fairway::btree::BTreeSet;
    /// let mut set = BTreeSet::from([1u32, 2, 3, 4, 5]);
    /// assert!(set.extract_if(..5, |k| k % 2 == 1).eq([1, 3]));
    /// assert!(set.into_iter().eq([2, 4, 5]));
    /// ```
    pub fn extract_if<F, R>(&mut self, range: R, pred: F) -> SetExtractIf<'_, K, R, F, A>
    where
        R: RangeBounds<K>,
        F: FnMut(&K) -> bool,
    {
        SetExtractIf {
            drain: Drain::new(&mut self.0, &range, KeysOnly(pred)),
            _range: range,
        }
    }
}

impl<K: TreeKey, V: TreeValue, F, A: Allocator + Clone> Drain<'_, K, V, F, A> {
    // Debug shows the next untested row, not the next match. Never
    // call the predicate or commit pending removals while formatting.
    fn peek(&self) -> Option<(K, V)> {
        if let Some(leaf) = &self.active {
            if self.scan.slot < leaf.len() {
                return Some(leaf.entry(self.scan.slot));
            }
            return self
                .map
                .upper_bound(K::from_storage(leaf.key(leaf.len() - 1)));
        }
        self.map.lower_bound(K::from_storage(self.start?))
    }

    // next() may pause on a staged leaf, while fold() edits the
    // original in place. Both leave the search path intact until here.
    fn commit(&mut self) {
        if self.scan.removed == 0 {
            return;
        }
        let first = self.scan.first;
        let first_removed = !self.scan.keep[0];
        let len = if let Some(leaf) = self.active.as_mut() {
            let len = leaf.len();
            leaf.compact::<K, V>(&self.scan.keep[..len]);
            self.map.root.erase_at::<V, _>(
                |b| b.rank(first),
                |dest| {
                    dest.clone_from(leaf);
                    Some((first_removed, ()))
                },
            );
            self.active = None;
            len
        } else {
            self.map
                .root
                .erase_at::<V, _>(
                    |b| b.rank(first),
                    |leaf| {
                        let len = leaf.len();
                        leaf.compact::<K, V>(&self.scan.keep[..len]);
                        Some((first_removed, len))
                    },
                )
                .expect("leaf with pending removals")
        };
        self.map.len -= self.scan.finish(len);
    }
}

impl<K: TreeKey, V: TreeValue, F, A: Allocator + Clone> Drop for Drain<'_, K, V, F, A> {
    fn drop(&mut self) {
        self.commit();
    }
}

impl<K: TreeKey, V: TreeValue, F: Predicate<K, V>, A: Allocator + Clone> Drain<'_, K, V, F, A> {
    // Stay in the current parent until a yield or a structural edit.
    // The next fence survives merges, splits and changes of minimum.
    #[inline]
    fn visit<B>(
        &mut self,
        mut acc: B,
        mut run: impl FnMut(&mut Scan<F>, &mut Leaf, &mut Option<Leaf>, B) -> B,
    ) -> B {
        while let Some(start) = self.start.take() {
            let mut fence = None;
            let (leaves, separators, first_slot) = match &mut self.map.root {
                Root::Empty => return acc,
                Root::Leaf(leaf) => {
                    self.scan.seek(leaf, start, false);
                    return run(&mut self.scan, leaf, &mut self.active, acc);
                }
                Root::Branch(root) => {
                    let mut b = root.as_mut();
                    loop {
                        let i = b.rank(start);
                        match &mut b.children {
                            Children::Branches(slots) => {
                                if i + 1 < b.len {
                                    fence = Some(b.separators[i].expand());
                                }
                                b = slots[i].as_deref_mut().unwrap();
                            }
                            Children::Leaves(slots) => {
                                break (&mut slots[i..b.len], &b.separators[i..b.len - 1], i);
                            }
                        }
                    }
                }
            };

            for (i, slot) in leaves.iter_mut().enumerate() {
                let leaf = slot.as_deref_mut().unwrap();
                let next = separators.get(i).map(|k| k.expand()).or(fence);
                self.start = next.filter(|&k| k <= self.scan.end);
                self.scan.seek(leaf, start, self.start.is_some());
                acc = run(&mut self.scan, leaf, &mut self.active, acc);
                if self.scan.removed != 0 {
                    // As for point deletion, an interior leaf can raise
                    // its minimum without invalidating the routing fence.
                    let len = leaf.len();
                    if self.active.is_some()
                        || (first_slot + i == 0 && !self.scan.keep[0])
                        || leaf.needs_repair(len - self.scan.removed)
                    {
                        return acc;
                    }
                    leaf.compact::<K, V>(&self.scan.keep[..len]);
                    self.map.len -= self.scan.finish(len);
                }
                if self.start.is_none() {
                    return acc;
                }
            }
        }
        acc
    }
}

impl<K: TreeKey, V: TreeValue, F: Predicate<K, V>, A: Allocator + Clone> Iterator
    for Drain<'_, K, V, F, A>
{
    type Item = (K, V);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(leaf) = &mut self.active {
            if let Some(pair) = self.scan.next::<K, V>(leaf) {
                return Some(pair);
            }
            self.commit();
        }
        self.visit(None, |scan, leaf, active, _| {
            let pair = scan.next::<K, V>(leaf)?;
            *active = Some(leaf.clone());
            Some(pair)
        })
    }

    // No leaf copy is needed between callbacks in a consuming fold.
    // Mark a row after the predicate and before yielding to the consumer,
    // so Drop can commit exactly the visited prefix on either panic.
    #[inline]
    fn fold<B, G: FnMut(B, Self::Item) -> B>(mut self, mut acc: B, mut f: G) -> B {
        let mut run = |scan: &mut Scan<F>, leaf: &mut Leaf, acc: B| {
            let lo = scan.slot;
            let hi = scan.limit;
            let (keys, values) = leaf.columns_mut::<K, V>();
            let mut flags = scan.keep[lo..hi].iter_mut();
            keys.fold_mut::<K, V, _>(
                lo,
                values[lo..hi].iter_mut(),
                acc,
                &mut |acc, (key, value)| {
                    let keep = flags.next().unwrap();
                    if scan.pred.test(&key, value) {
                        *keep = false;
                        scan.removed += 1;
                        f(acc, (key, *value))
                    } else {
                        acc
                    }
                },
            )
        };
        if let Some(leaf) = &mut self.active {
            acc = run(&mut self.scan, leaf, acc);
            self.commit();
        }
        while self.start.is_some() {
            acc = self.visit(acc, |scan, leaf, _, acc| run(scan, leaf, acc));
            self.commit();
        }
        acc
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.map.len() - self.scan.removed))
    }
}

impl<K: TreeKey, V: TreeValue, F: Predicate<K, V>, A: Allocator + Clone> FusedIterator
    for Drain<'_, K, V, F, A>
{
}

impl<
    K: TreeKey,
    V: TreeValue,
    R: RangeBounds<K>,
    F: FnMut(&K, &mut V) -> bool,
    A: Allocator + Clone,
> Iterator for ExtractIf<'_, K, V, R, F, A>
{
    type Item = (K, V);
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        self.drain.next()
    }
    #[inline(always)]
    fn fold<B, G: FnMut(B, Self::Item) -> B>(self, init: B, f: G) -> B {
        self.drain.fold(init, f)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.drain.size_hint()
    }
}

impl<K: TreeKey, R: RangeBounds<K>, F: FnMut(&K) -> bool, A: Allocator + Clone> Iterator
    for SetExtractIf<'_, K, R, F, A>
{
    type Item = K;
    #[inline(always)]
    fn next(&mut self) -> Option<K> {
        self.drain.next().map(|(k, ())| k)
    }
    #[inline(always)]
    fn fold<B, G: FnMut(B, K) -> B>(self, init: B, mut f: G) -> B {
        self.drain.fold(init, |a, (k, ())| f(a, k))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.drain.size_hint()
    }
}

impl<K: TreeKey, R: RangeBounds<K>, F: FnMut(&K) -> bool, A: Allocator + Clone> FusedIterator
    for SetExtractIf<'_, K, R, F, A>
{
}

impl<
    K: TreeKey,
    V: TreeValue,
    R: RangeBounds<K>,
    F: FnMut(&K, &mut V) -> bool,
    A: Allocator + Clone,
> FusedIterator for ExtractIf<'_, K, V, R, F, A>
{
}

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, R, F, A: Allocator + Clone> fmt::Debug
    for ExtractIf<'_, K, V, R, F, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtractIf")
            .field("peek", &self.drain.peek())
            .finish_non_exhaustive()
    }
}

impl<K: TreeKey + fmt::Debug, R, F, A: Allocator + Clone> fmt::Debug
    for SetExtractIf<'_, K, R, F, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtractIf")
            .field("peek", &self.drain.peek().map(|(key, ())| key))
            .finish_non_exhaustive()
    }
}
