//! An ordered map with packed leaves and double-ended traversal.
use super::{
    Branch, Children, Leaf, Root, TreeKey,
    cursor::{self, LeafRun, Path, Walk},
};
use crate::btree::{
    TreeValue,
    projections::{IntoKeys, IntoValues, Keys, Values},
};
use core::{
    marker::PhantomData,
    ops::{Bound, RangeBounds},
};
use fearless_simd::Level;
use std::alloc::Allocator;

pub struct Cursor<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global>(
    cursor::Cursor<'a, K, A>,
    PhantomData<V>,
);

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for Cursor<'_, K, V, A> {
    fn default() -> Self {
        Self(cursor::Cursor::default(), PhantomData)
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Cursor<'_, K, V, A> {
    pub fn entry(&self) -> Option<(K, V)> {
        self.0.entry()
    }
    pub fn advance(&mut self) {
        self.0.advance();
    }
    pub fn retreat(&mut self) {
        self.0.retreat();
    }
}

/// An ordered map storing fixed-width keys and values in packed leaves.
/// Iteration decodes keys by value and borrows the values.
#[derive(Clone)]
pub struct BTreeMap<K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    pub(super) root: Root<K, A>,
    pub(super) len: usize,
    pub(super) alloc: A,
    // Empty const trees need no detection. Bind the level when populated
    // so repeated point lookups read immutable state, not the global detector.
    pub(super) level: Level,
    marker: PhantomData<V>,
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> core::ops::Index<&K> for BTreeMap<K, V, A> {
    type Output = V;
    #[inline]
    fn index(&self, key: &K) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K: TreeKey, V: TreeValue> Default for BTreeMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: TreeKey, V: TreeValue> BTreeMap<K, V> {
    pub const fn new() -> Self {
        Self::new_in(std::alloc::Global)
    }
    pub fn build(entries: &[(K, V)]) -> Self {
        Self::build_in(entries, std::alloc::Global)
    }
    pub fn build_with_fill(entries: &[(K, V)], fill: f32) -> Self {
        Self::build_with_fill_in(entries, fill, std::alloc::Global)
    }
    pub fn from_sorted(entries: &[(K, V)]) -> Option<Self> {
        Self::from_sorted_in(entries, std::alloc::Global)
    }
    pub fn from_sorted_with_fill(entries: &[(K, V)], fill: f32) -> Option<Self> {
        Self::from_sorted_with_fill_in(entries, fill, std::alloc::Global)
    }
    /// Highway column loader: retains the first value of each duplicate key.
    pub fn build_columns(keys: &[K], values: &[V], fill: f32) -> Self {
        Self::build_columns_in(keys, values, fill, std::alloc::Global)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    /// Create an empty map. Branches and leaves are allocated lazily in `alloc`.
    pub const fn new_in(alloc: A) -> Self {
        Self {
            root: Root::Empty,
            alloc,
            len: 0,
            level: Level::baseline(),
            marker: PhantomData,
        }
    }
    /// Allocator for new nodes and bulk construction buffers.
    pub fn allocator(&self) -> &A {
        &self.alloc
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        self.root = Root::Empty;
        self.len = 0;
    }
    pub fn swap(&mut self, other: &mut Self) {
        core::mem::swap(self, other);
    }
    pub fn compare_keys(&self, left: K, right: K) -> core::cmp::Ordering {
        left.storage().cmp(&right.storage())
    }

    pub fn height(&self) -> usize {
        let mut node = match &self.root {
            Root::Empty => return 0,
            Root::Leaf(_) => return 1,
            Root::Branch(node) => &**node,
        };
        let mut height = 2;
        while let Children::Branches(slots) = &node.children {
            node = slots[0].as_deref().expect("live branch");
            height += 1;
        }
        height
    }

    pub fn allocated_node_bytes(&self) -> usize {
        fn bytes<K: TreeKey, A: Allocator + Clone>(node: &Branch<K, A>) -> usize {
            core::mem::size_of::<Branch<K, A>>()
                + match &node.children {
                    Children::Leaves(_) => node.len * core::mem::size_of::<Leaf>(),
                    Children::Branches(slots) => slots[..node.len]
                        .iter()
                        .flatten()
                        .map(|child| bytes(child))
                        .sum(),
                }
        }
        match &self.root {
            Root::Empty => 0,
            Root::Leaf(_) => core::mem::size_of::<Leaf>(),
            Root::Branch(node) => bytes(node),
        }
    }

    /// Borrow the value of an exact key. Use `get(&key).copied()` for an owned value.
    #[inline(always)]
    pub fn get(&self, key: &K) -> Option<&V> {
        super::ops::query::get::<K, V, _>(self.level, &self.root, key.storage())
    }
    /// Return the decoded key and a reference to its value.
    #[inline]
    pub fn get_key_value(&self, key: &K) -> Option<(K, &V)> {
        // TreeKey is sealed: equal keys have identical packed representations.
        self.get(key).map(|v| (*key, v))
    }

    #[inline(always)]
    pub fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }
    #[inline]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        super::ops::query::get_mut(self.level, &mut self.root, key.storage())
    }
    pub fn update(&mut self, key: K, edit: impl FnOnce(&mut V)) -> Option<V> {
        let slot = self.get_mut(&key)?;
        edit(slot);
        Some(*slot)
    }

    fn insert_mode(&mut self, key: K, value: V, replace: bool) -> Option<V> {
        if self.len == 0 {
            self.level = Level::new();
        }
        let old = self
            .root
            .insert(self.level, key, value, replace, &self.alloc);
        self.len += usize::from(old.is_none());
        old
    }
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.insert_mode(key, value, true)
    }
    /// Insert only if vacant. Returns a copy of the existing value on a collision.
    pub fn insert_unique(&mut self, key: K, value: V) -> Option<V> {
        self.insert_mode(key, value, false)
    }
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let old = self.root.erase(self.level, *key)?;
        self.len -= 1;
        Some(old)
    }
    /// Remove a matching entry, returning the key and value by ownership.
    #[inline]
    pub fn remove_entry(&mut self, key: &K) -> Option<(K, V)> {
        self.remove(key).map(|v| (*key, v))
    }

    /// Remove and return the smallest entry, or `None` if empty.
    pub fn pop_first(&mut self) -> Option<(K, V)> {
        self.pop_edge::<false>()
    }

    /// Remove and return the largest entry, or `None` if empty.
    pub fn pop_last(&mut self) -> Option<(K, V)> {
        self.pop_edge::<true>()
    }

    fn pop_edge<const BACK: bool>(&mut self) -> Option<(K, V)> {
        let pair = self.root.pop_edge::<V, BACK>()?;
        self.len -= 1;
        Some(pair)
    }

    pub fn remove_and_next(&mut self, key: K) -> Option<(K, V)> {
        self.remove(&key)?;
        self.upper_bound(key)
    }

    pub fn lower_bound(&self, key: K) -> Option<(K, V)> {
        let mut result = None;
        self.visit_lower_bounds(core::slice::from_ref(&key), |entry| result = entry);
        result
    }
    pub fn upper_bound(&self, key: K) -> Option<(K, V)> {
        let mut result = None;
        self.visit_upper_bounds(core::slice::from_ref(&key), |entry| result = entry);
        result
    }
    pub fn visit_find_values<'a>(&'a self, keys: &[K], mut visitor: impl FnMut(Option<&'a V>)) {
        if super::ops::query::find::<K, V, false, _>(&self.root, keys, &mut visitor) {
            return;
        }
        for &key in keys {
            visitor(self.get(&key));
        }
    }
    pub fn visit_lower_bounds(&self, keys: &[K], mut visitor: impl FnMut(Option<(K, V)>)) {
        super::ops::query::bounds::<K, V, false, false, _>(self, keys, move |cursor| {
            visitor(cursor.entry())
        });
    }
    pub fn visit_upper_bounds(&self, keys: &[K], mut visitor: impl FnMut(Option<(K, V)>)) {
        super::ops::query::bounds::<K, V, false, true, _>(self, keys, move |cursor| {
            visitor(cursor.entry())
        });
    }
    pub fn contains_batch(&self, keys: &[K], out: &mut [bool]) {
        let mut slots = out[..keys.len()].iter_mut();
        if super::ops::query::find::<K, V, true, _>(&self.root, keys, |hit| {
            *slots.next().unwrap() = hit.is_some()
        }) {
            return;
        }
        for (&key, out) in keys.iter().zip(&mut out[..keys.len()]) {
            *out = self.contains_key(&key);
        }
    }
    pub fn lookup_batch(&self, keys: &[K], out: &mut [Option<V>]) {
        let mut slots = out[..keys.len()].iter_mut();
        if super::ops::query::find::<K, V, true, _>(&self.root, keys, |hit| {
            *slots.next().unwrap() = hit.copied()
        }) {
            return;
        }
        for (&key, out) in keys.iter().zip(&mut out[..keys.len()]) {
            *out = self.get(&key).copied();
        }
    }
    pub fn lookup_batch_into(&self, keys: &[K], out: &mut [V], hits: &mut [bool]) {
        let mut slots = out[..keys.len()].iter_mut().zip(&mut hits[..keys.len()]);
        if super::ops::query::find::<K, V, true, _>(&self.root, keys, |hit| {
            let (slot, found) = slots.next().unwrap();
            if let Some(value) = hit {
                *slot = *value;
            }
            *found = hit.is_some();
        }) {
            return;
        }
        for ((&key, out), hit) in keys
            .iter()
            .zip(&mut out[..keys.len()])
            .zip(&mut hits[..keys.len()])
        {
            let value = self.get(&key).copied();
            if let Some(value) = value {
                *out = value;
            }
            *hit = value.is_some();
        }
    }
    pub fn lower_bound_batch(&self, keys: &[K], out: &mut [Option<(K, V)>]) {
        self.write_lower_bounds(keys, out, |cursor| cursor.entry());
    }
    pub fn lower_bound_cursors<'a>(&'a self, keys: &[K], out: &mut [Cursor<'a, K, V, A>]) {
        self.write_lower_bounds(keys, out, |cursor| cursor);
    }
    pub(super) fn write_lower_bounds<'a, T>(
        &'a self,
        keys: &[K],
        out: &mut [T],
        mut project: impl FnMut(Cursor<'a, K, V, A>) -> T,
    ) {
        let mut slots = out[..keys.len()].iter_mut();
        super::ops::query::bounds::<K, V, true, false, _>(self, keys, move |cursor| {
            *slots.next().unwrap() = project(Cursor(cursor, PhantomData));
        });
    }

    /// Iterate over decoded keys and borrowed values in key order.
    /// For full traversals, `fold` and `for_each`
    /// use a loop specialized to each leaf's key width.
    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V, A> {
        let (front_path, front) =
            Walk::edge(&self.root, false).map_or((None, None), |walk| (walk.path, Some(walk.run)));
        Iter {
            front_path,
            back_path: None,
            middle: self.len - front.as_ref().map_or(0, LeafRun::len),
            root: &self.root,
            front,
            back: None,
        }
    }
    /// The smallest key and its value. Compressed keys are decoded by value.
    pub fn first_key_value(&self) -> Option<(K, &V)> {
        self.edge(false)
    }
    /// The largest key and its value.
    pub fn last_key_value(&self) -> Option<(K, &V)> {
        self.edge(true)
    }
    fn edge(&self, back: bool) -> Option<(K, &V)> {
        let leaf = match &self.root {
            Root::Empty => return None,
            Root::Leaf(leaf) => leaf.as_ref(),
            Root::Branch(node) => {
                let mut branch = node.as_ref();
                loop {
                    let i = if back { branch.len - 1 } else { 0 };
                    match &branch.children {
                        Children::Branches(slots) => branch = slots[i].as_deref()?,
                        Children::Leaves(slots) => break slots[i].as_deref()?,
                    }
                }
            }
        };
        let i = if back { leaf.len() - 1 } else { 0 };
        Some((K::from_storage(leaf.key(i)), leaf.value_ref::<K, V>(i)))
    }
    /// Ordered keys, decoded by value from the packed leaf.
    pub fn keys(&self) -> Keys<'_, K, V, A> {
        Keys(self.iter())
    }

    /// Borrow each value in key order.
    pub fn values(&self) -> Values<'_, K, V, A> {
        Values(self.iter())
    }

    /// Consume the map, yielding keys in ascending order.
    #[inline]
    pub fn into_keys(self) -> IntoKeys<K, V, A> {
        IntoKeys(self.into_iter())
    }

    /// Consume the map, yielding values in ascending key order.
    #[inline]
    pub fn into_values(self) -> IntoValues<K, V, A> {
        IntoValues(self.into_iter())
    }

    /// Panics for reversed bounds or equal, doubly excluded bounds.
    pub fn range(&self, bounds: impl RangeBounds<K>) -> Range<'_, K, V, A> {
        Range {
            root: Some(&self.root),
            front: None,
            back: None,
            bounds: range_bounds(bounds),
        }
    }

    pub(crate) fn from_ordered(
        alloc: A,
        len: usize,
        fill: f32,
        entry: impl Fn(usize) -> (K, V),
    ) -> Self {
        Self {
            root: Root::build_ordered(&alloc, len, fill, entry),
            alloc,
            len,
            level: Level::new(),
            marker: PhantomData,
        }
    }
    /// Pack strictly increasing entries in `alloc`; return `None` for duplicates or disorder.
    pub fn from_sorted_in(entries: &[(K, V)], alloc: A) -> Option<Self> {
        Self::from_sorted_with_fill_in(entries, 1.0, alloc)
    }
    pub fn from_sorted_with_fill_in(entries: &[(K, V)], fill: f32, alloc: A) -> Option<Self> {
        entries
            .windows(2)
            .all(|w| w[0].0 < w[1].0)
            .then(|| Self::from_ordered(alloc, entries.len(), fill, |i| entries[i]))
    }
    /// Build in bulk. As with repeated insertions, the last value of a key wins.
    pub fn build_in(entries: &[(K, V)], alloc: A) -> Self {
        Self::build_with_fill_in(entries, 1.0, alloc)
    }
    pub fn build_with_fill_in(entries: &[(K, V)], fill: f32, alloc: A) -> Self {
        if let Some(sorted) = Self::from_sorted_with_fill_in(entries, fill, alloc.clone()) {
            return sorted;
        }
        // The packed sort retains the first index. Feed it in reverse
        // order so duplicates have the same meaning as in extend().
        let rev = |i: usize| entries[entries.len() - 1 - i];
        Self::build_unordered(alloc, entries.len(), fill, |i| rev(i).0, |i| rev(i).1)
    }

    /// Highway column loader: retains the first value of each duplicate key.
    pub fn build_columns_in(keys: &[K], values: &[V], fill: f32, alloc: A) -> Self {
        assert_eq!(keys.len(), values.len());
        if keys.windows(2).all(|w| w[0] < w[1]) {
            Self::from_ordered(alloc, keys.len(), fill, |i| (keys[i], values[i]))
        } else {
            Self::build_unordered(alloc, keys.len(), fill, |i| keys[i], |i| values[i])
        }
    }

    fn build_unordered(
        alloc: A,
        len: usize,
        fill: f32,
        key: impl Fn(usize) -> K,
        value: impl Fn(usize) -> V,
    ) -> Self {
        use crate::SimdSlice;
        // Sorting the index as a tie-breaker retains the first supplied value.
        if K::WIDTH == 4 && len <= u32::MAX as usize {
            let mut ordered = crate::collect_in(
                (0..len)
                    // Fuse the sign bias into packing: signed SIMD sort then
                    // compares the high word in unsigned storage order.
                    .map(|i| (((key(i).storage() << 32) as i64) ^ i64::MIN) | i as i64),
                alloc.clone(),
            );
            ordered.simd_sort_unstable();
            let len = dedup_indexed(&mut ordered);
            ordered.truncate(len);
            return Self {
                root: Root::build_indexed(&alloc, &ordered, fill, value),
                alloc,
                len: ordered.len(),
                level: Level::new(),
                marker: PhantomData,
            };
        }
        let mut ordered = crate::collect_in(
            (0..len).map(|i| (u128::from(key(i).storage()) << 64) | i as u128),
            alloc.clone(),
        );
        ordered.simd_sort_unstable();
        ordered.dedup_by_key(|word| *word >> 64);
        Self::from_ordered(alloc, ordered.len(), fill, |i| {
            let word = ordered[i];
            (
                K::from_storage((word >> 64) as u64),
                value(word as u64 as usize),
            )
        })
    }
}

pub(super) fn range_bounds<K: TreeKey>(bounds: impl RangeBounds<K>) -> (Bound<K>, Bound<K>) {
    let start = bounds.start_bound();
    let end = bounds.end_bound();
    use Bound::{Excluded, Included};
    match (start, end) {
        (Excluded(a), Excluded(b)) => assert!(a < b, "empty or reversed exclusive range"),
        (Included(a) | Excluded(a), Included(b) | Excluded(b)) => {
            assert!(a <= b, "reversed range")
        }
        _ => {}
    }

    (start.cloned(), end.cloned())
}

/// Forward and reverse traversal of a compact tree.
#[derive(Clone)]
pub struct Iter<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    root: &'a Root<K, A>,
    front: Option<LeafRun<'a, V>>,
    back: Option<LeafRun<'a, V>>,
    front_path: Option<Path<'a, K, A>>,
    back_path: Option<Path<'a, K, A>>,
    // Entries in whole leaves not yet claimed by either end.
    middle: usize,
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for Iter<'_, K, V, A> {
    fn default() -> Self {
        Self {
            root: &Root::Empty,
            front: None,
            back: None,
            front_path: None,
            back_path: None,
            middle: 0,
        }
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iter<'a, K, V, A> {
    #[inline(always)]
    fn fold_leaves<B>(
        &mut self,
        mut acc: B,
        mut f: impl FnMut(B, (K, &'a V)) -> B,
        prefetch: bool,
    ) -> B {
        // Only the two claimed endpoints can be partially consumed.
        // Every leaf between them starts at slot zero.
        if let Some(front) = &mut self.front {
            acc = front.fold_remaining::<K, _>(acc, &mut f);
        }
        if let Some(path) = &mut self.front_path {
            while self.middle != 0 {
                let leaf = path.adjacent(false).expect("unclaimed leaf");
                let mut run = LeafRun::new::<K>(leaf, 0);
                self.middle -= run.len();
                if prefetch {
                    path.prefetch_sibling();
                }
                acc = run.fold_remaining::<K, _>(acc, &mut f);
            }
        }
        if let Some(back) = &mut self.back {
            acc = back.fold_remaining::<K, _>(acc, &mut f);
        }
        acc
    }

    // Values need only the unconsumed slices at the ends and the
    // packed value columns between them. Skip key-width decoding.
    #[inline(always)]
    pub(super) fn reduce_values<const BACK: bool, B>(
        mut self,
        init: B,
        mut f: impl FnMut(B, &'a V) -> B,
    ) -> B {
        use fearless_simd::Simd;
        let walk = {
            #[inline(always)]
            move || {
                let mut acc = init;
                if BACK {
                    while let Some(run) = self.back_run() {
                        acc = run.take_values().iter().rfold(acc, &mut f);
                    }
                } else {
                    if let Some(front) = &mut self.front {
                        acc = front.take_values().iter().fold(acc, &mut f);
                    }
                    if let Some(path) = &mut self.front_path {
                        while self.middle != 0 {
                            let slots = path.next_siblings();
                            for (i, slot) in slots.iter().enumerate() {
                                if let Some(Some(next)) = slots.get(i + 1) {
                                    next.prefetch_all();
                                }
                                let leaf = slot.as_deref().expect("live leaf");
                                self.middle -= leaf.len();
                                acc = leaf.fold_values::<K, V, _>(acc, &mut f);
                                if self.middle == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(back) = &mut self.back {
                        acc = back.take_values().iter().fold(acc, &mut f);
                    }
                }
                acc
            }
        };
        fairytile::select_simd!(s, simd => s.vectorize(walk), scalar => walk(),)
    }

    #[inline]
    fn back_run(&mut self) -> Option<&mut LeafRun<'a, V>> {
        if self.back.as_ref().is_some_and(|run| run.len() != 0) {
            return self.back.as_mut();
        }
        if self.middle == 0 {
            return self.front.as_mut().filter(|run| run.len() != 0);
        }
        let back = if let Some(ref mut back) = self.back {
            *back = LeafRun::new::<K>(self.back_path.as_mut()?.adjacent(true)?, 0);
            back
        } else {
            let walk = Walk::edge(self.root, true)?;
            self.back_path = walk.path;
            self.back.insert(walk.run)
        };
        self.middle -= back.len();
        Some(back)
    }

    // A bulk consumer exhausts this run before asking for another one.
    #[inline]
    pub(super) fn front_run(&mut self) -> Option<&mut LeafRun<'a, V>> {
        let front = self.front.as_mut()?;
        if front.len() == 0 {
            if self.middle == 0 {
                return self.back.as_mut().filter(|back| back.len() != 0);
            }
            *front = LeafRun::new::<K>(self.front_path.as_mut()?.adjacent(false)?, 0);
            self.middle -= front.len();
        }
        Some(front)
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for Iter<'a, K, V, A> {
    type Item = (K, &'a V);
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let front = self.front.as_mut()?;
        if let Some(entry) = front.pop::<K, false>() {
            return Some(entry);
        }
        if self.middle == 0 {
            return self.back.as_mut()?.pop::<K, false>();
        }
        // Each unclaimed leaf is nonempty; its first entry is always slot zero.
        *front = LeafRun::new::<K>(self.front_path.as_mut()?.adjacent(false)?, 0);
        self.middle -= front.len();
        front.pop::<K, false>()
    }
    // Specialize the whole reduction, including the visitor, once per walk.
    #[inline(always)]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(mut self, init: B, f: F) -> B {
        use fearless_simd::Simd;
        // AVX2 gains from two-leaf lookahead for wide-key reductions.
        // Skip the extra loads for narrower keys and unit folds (for_each).
        fairytile::select_simd!(
            s,
            avx512 => s.vectorize(#[inline(always)] move || self.fold_leaves(init, f, false)),
            avx2 => s.vectorize(
                #[inline(always)]
                move || self.fold_leaves(init, f, K::WIDTH == 8 && size_of::<B>() != 0),
            ),
            portable => s.vectorize(#[inline(always)] move || self.fold_leaves(init, f, false)),
            scalar => self.fold_leaves(init, f, false),
        )
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len();
        (n, Some(n))
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for Iter<'_, K, V, A> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.back_run()?.pop::<K, true>()
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> ExactSizeIterator for Iter<'_, K, V, A> {
    fn len(&self) -> usize {
        self.middle
            + self.front.as_ref().map_or(0, LeafRun::len)
            + self.back.as_ref().map_or(0, LeafRun::len)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> core::iter::FusedIterator
    for Iter<'_, K, V, A>
{
}

/// Ordered traversal inside a pair of key bounds. Each end seeks on first use.
#[derive(Clone)]
pub struct Range<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global> {
    root: Option<&'a Root<K, A>>,
    front: Option<Walk<'a, K, V, A>>,
    back: Option<Walk<'a, K, V, A>>,
    bounds: (Bound<K>, Bound<K>),
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for Range<'_, K, V, A> {
    fn default() -> Self {
        Self {
            root: None,
            front: None,
            back: None,
            bounds: (Bound::Unbounded, Bound::Unbounded),
        }
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Range<'a, K, V, A> {
    fn start<const BACK: bool>(root: &'a Root<K, A>, bound: Bound<K>) -> Option<Walk<'a, K, V, A>> {
        match bound {
            Bound::Included(key) => Walk::seek::<BACK>(root, key.storage(), true),
            Bound::Excluded(key) => Walk::seek::<BACK>(root, key.storage(), false),
            Bound::Unbounded => Walk::edge(root, BACK),
        }
    }

    fn step<const BACK: bool>(&mut self) -> Option<(K, &'a V)> {
        let root = self.root?;
        let (walk, bound, other) = if BACK {
            (
                &mut self.back,
                &mut self.bounds.1,
                (self.bounds.0, Bound::Unbounded),
            )
        } else {
            (
                &mut self.front,
                &mut self.bounds.0,
                (Bound::Unbounded, self.bounds.1),
            )
        };
        if walk.is_none() {
            *walk = Self::start::<BACK>(root, *bound);
        }
        let entry = walk.as_mut().and_then(|at| {
            at.pop::<BACK>().or_else(|| {
                at.adjacent(BACK)?;
                at.pop::<BACK>()
            })
        });
        // The opposite walk may already own part of this leaf. Advancing
        // the exclusive bound makes mixed next/next_back calls meet once.
        if let Some((key, value)) = entry
            && other.contains(&key)
        {
            *bound = Bound::Excluded(key);
            return Some((key, value));
        }
        self.root = None;
        None
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for Range<'a, K, V, A> {
    type Item = (K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        self.step::<false>()
    }
    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, mut acc: B, mut f: F) -> B {
        let Some(root) = self.root else {
            return acc;
        };
        let Some(mut walk) = self
            .front
            .or_else(|| Self::start::<false>(root, self.bounds.0))
        else {
            return acc;
        };
        // next_back() has already moved the upper bound past every
        // consumed key, including when both ends are in the same run.
        loop {
            let last = walk.limit(root, self.bounds.1);
            acc = walk.run.fold_remaining::<K, _>(acc, &mut f);
            if last || walk.adjacent(false).is_none() {
                return acc;
            }
        }
    }
    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for Range<'_, K, V, A> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.step::<true>()
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> core::iter::FusedIterator
    for Range<'_, K, V, A>
{
}

impl<K: TreeKey, A: Allocator + Clone> BTreeMap<K, (), A> {
    pub(super) fn from_ordered_set32_biased(alloc: A, words: &[i32], fill: f32) -> Self {
        Self {
            root: Root::build_set32_biased(&alloc, words, fill),
            alloc,
            len: words.len(),
            level: Level::new(),
            marker: PhantomData,
        }
    }
}

// Adjacent packed words compare by their high halves. Skip whole runs of
// distinct keys without rewriting their indices, then compact in place.
fn dedup_indexed(words: &mut [i64]) -> usize {
    let mut read = 1;
    while read + 16 <= words.len() {
        let mut duplicate = false;
        for i in read..read + 16 {
            duplicate |= words[i - 1] >> 32 == words[i] >> 32;
        }
        if duplicate {
            break;
        }
        read += 16;
    }
    let mut write = read;
    for i in read..words.len() {
        if words[i - 1] >> 32 != words[i] >> 32 {
            words[write] = words[i];
            write += 1;
        }
    }
    write
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Copy for Cursor<'_, K, V, A> {}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Clone for Cursor<'_, K, V, A> {
    fn clone(&self) -> Self {
        *self
    }
}
