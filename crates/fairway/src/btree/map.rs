//! An ordered map with packed leaves and double-ended traversal.
use super::{
    Branch, Children, Leaf, Root, TreeKey,
    cursor::{self, LeafRun, Path, Walk},
};
use crate::btree::{InsertHint, TreeValue};
use core::{
    marker::PhantomData,
    ops::{Bound, RangeBounds},
};
use fearless_simd::Level;

#[derive(Clone, Copy)]
pub struct Cursor<'a, K: TreeKey, V: TreeValue>(cursor::Cursor<'a, K>, PhantomData<V>);

impl<K: TreeKey, V: TreeValue> Default for Cursor<'_, K, V> {
    fn default() -> Self {
        Self(cursor::Cursor::default(), PhantomData)
    }
}

impl<K: TreeKey, V: TreeValue> Cursor<'_, K, V> {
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

#[derive(Clone)]
pub struct BTreeMap<K: TreeKey, V: TreeValue> {
    pub(super) root: Root<K>,
    pub(super) len: usize,
    // Empty const trees need no detection. Bind the level when populated
    // so repeated point lookups read immutable state, not the global detector.
    level: Level,
    marker: PhantomData<V>,
}

impl<K: TreeKey, V: TreeValue> Default for BTreeMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: TreeKey, V: TreeValue> BTreeMap<K, V> {
    pub const fn new() -> Self {
        Self {
            root: Root::Empty,
            len: 0,
            level: Level::baseline(),
            marker: PhantomData,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn clear(&mut self) {
        *self = Self::new();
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
        fn bytes<K: TreeKey>(node: &Branch<K>) -> usize {
            core::mem::size_of::<Branch<K>>()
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

    pub fn get(&self, key: K) -> Option<V> {
        self.get_ref(key).copied()
    }
    #[inline(always)]
    pub fn get_ref(&self, key: K) -> Option<&V> {
        super::ops::query::get::<K, V>(self.level, &self.root, key.storage())
    }
    #[inline(always)]
    pub fn contains_key(&self, key: K) -> bool {
        self.get_ref(key).is_some()
    }
    pub fn get_mut(&mut self, key: K) -> Option<&mut V> {
        let key = key.storage();
        let leaf = self.root.leaf_mut(key)?;
        leaf.find(key).map(|slot| leaf.value_mut::<K, V>(slot))
    }
    pub fn get_or_insert_default(&mut self, key: K) -> &mut V {
        if !self.contains_key(key) {
            self.insert_unique(key, V::default());
        }
        self.get_mut(key).expect("inserted value")
    }
    pub fn update(&mut self, key: K, edit: impl FnOnce(&mut V)) -> Option<V> {
        let slot = self.get_mut(key)?;
        edit(slot);
        Some(*slot)
    }

    fn insert_mode(&mut self, key: K, value: V, replace: bool) -> Option<V> {
        if self.len == 0 {
            self.level = Level::new();
        }
        let old = self.root.insert(self.level, key, value, replace);
        self.len += usize::from(old.is_none());
        old
    }
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.insert_mode(key, value, true)
    }
    pub fn insert_unique(&mut self, key: K, value: V) -> Option<V> {
        self.insert_mode(key, value, false)
    }
    // Advisory hints preserve semantics via the full route in this stage.
    pub fn insert_hinted(&mut self, _: InsertHint<K>, key: K, value: V) -> Option<V> {
        self.insert(key, value)
    }
    pub fn insert_unique_hinted(&mut self, _: InsertHint<K>, key: K, value: V) -> Option<V> {
        self.insert_unique(key, value)
    }
    pub fn remove(&mut self, key: K) -> Option<V> {
        let old = self.root.erase(self.level, key)?;
        self.len -= 1;
        Some(old)
    }
    pub fn remove_and_next(&mut self, key: K) -> Option<(K, V)> {
        self.remove(key)?;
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
        if super::ops::query::find::<K, V, false>(&self.root, keys, &mut visitor) {
            return;
        }
        for &key in keys {
            visitor(self.get_ref(key));
        }
    }
    pub fn visit_lower_bounds(&self, keys: &[K], mut visitor: impl FnMut(Option<(K, V)>)) {
        super::ops::query::bounds::<K, V, false, false>(&self.root, keys, move |cursor| {
            visitor(cursor.entry())
        });
    }
    pub fn visit_upper_bounds(&self, keys: &[K], mut visitor: impl FnMut(Option<(K, V)>)) {
        super::ops::query::bounds::<K, V, false, true>(&self.root, keys, move |cursor| {
            visitor(cursor.entry())
        });
    }
    pub fn contains_batch(&self, keys: &[K], out: &mut [bool]) {
        let mut slots = out[..keys.len()].iter_mut();
        if super::ops::query::find::<K, V, true>(&self.root, keys, |hit| {
            *slots.next().unwrap() = hit.is_some()
        }) {
            return;
        }
        for (&key, out) in keys.iter().zip(&mut out[..keys.len()]) {
            *out = self.contains_key(key);
        }
    }
    pub fn lookup_batch(&self, keys: &[K], out: &mut [Option<V>]) {
        let mut slots = out[..keys.len()].iter_mut();
        if super::ops::query::find::<K, V, true>(&self.root, keys, |hit| {
            *slots.next().unwrap() = hit.copied()
        }) {
            return;
        }
        for (&key, out) in keys.iter().zip(&mut out[..keys.len()]) {
            *out = self.get(key);
        }
    }
    pub fn lookup_batch_into(&self, keys: &[K], out: &mut [V], hits: &mut [bool]) {
        let mut slots = out[..keys.len()].iter_mut().zip(&mut hits[..keys.len()]);
        if super::ops::query::find::<K, V, true>(&self.root, keys, |hit| {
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
            let value = self.get(key);
            if let Some(value) = value {
                *out = value;
            }
            *hit = value.is_some();
        }
    }
    pub fn lower_bound_batch(&self, keys: &[K], out: &mut [Option<(K, V)>]) {
        self.write_lower_bounds(keys, out, |cursor| cursor.entry());
    }
    pub fn lower_bound_cursors<'a>(&'a self, keys: &[K], out: &mut [Cursor<'a, K, V>]) {
        self.write_lower_bounds(keys, out, |cursor| cursor);
    }
    pub(super) fn write_lower_bounds<'a, T>(
        &'a self,
        keys: &[K],
        out: &mut [T],
        mut project: impl FnMut(Cursor<'a, K, V>) -> T,
    ) {
        let mut slots = out[..keys.len()].iter_mut();
        super::ops::query::bounds::<K, V, true, false>(&self.root, keys, move |cursor| {
            *slots.next().unwrap() = project(Cursor(cursor, PhantomData));
        });
    }

    /// Iterates in key order. For full traversals, `fold` and `for_each`
    /// use a loop specialized to each leaf's key width.
    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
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
    pub fn range(&self, bounds: impl RangeBounds<K>) -> Range<'_, K, V> {
        let walk = match bounds.start_bound() {
            Bound::Included(&key) => Walk::seek(&self.root, key.storage(), false),
            Bound::Excluded(&key) => Walk::seek(&self.root, key.storage(), true),
            Bound::Unbounded => Walk::edge(&self.root, false),
        };
        Range {
            walk,
            stop: bounds.end_bound().cloned(),
        }
    }

    pub(crate) fn from_ordered(len: usize, fill: f32, entry: impl Fn(usize) -> (K, V)) -> Self {
        Self {
            root: Root::build_ordered(len, fill, entry),
            len,
            level: Level::new(),
            marker: PhantomData,
        }
    }
    pub fn from_sorted(entries: &[(K, V)]) -> Option<Self> {
        Self::from_sorted_with_fill(entries, 1.0)
    }
    pub fn from_sorted_with_fill(entries: &[(K, V)], fill: f32) -> Option<Self> {
        entries
            .windows(2)
            .all(|w| w[0].0 < w[1].0)
            .then(|| Self::from_ordered(entries.len(), fill, |i| entries[i]))
    }
    pub fn build(entries: &[(K, V)]) -> Self {
        Self::build_with_fill(entries, 1.0)
    }
    pub fn build_with_fill(entries: &[(K, V)], fill: f32) -> Self {
        if let Some(sorted) = Self::from_sorted_with_fill(entries, fill) {
            return sorted;
        }
        Self::build_unordered(entries.len(), fill, |i| entries[i].0, |i| entries[i].1)
    }

    pub fn build_columns(keys: &[K], values: &[V], fill: f32) -> Self {
        assert_eq!(keys.len(), values.len());
        if keys.windows(2).all(|w| w[0] < w[1]) {
            Self::from_ordered(keys.len(), fill, |i| (keys[i], values[i]))
        } else {
            Self::build_unordered(keys.len(), fill, |i| keys[i], |i| values[i])
        }
    }

    fn build_unordered(
        len: usize,
        fill: f32,
        key: impl Fn(usize) -> K,
        value: impl Fn(usize) -> V,
    ) -> Self {
        use crate::sort::{Order, sort};
        // Sorting the index as a tie-breaker retains the first supplied value.
        if K::WIDTH == 4 && len <= u32::MAX as usize {
            let mut ordered: Vec<_> = (0..len)
                .map(|i| (key(i).storage() << 32) | i as u64)
                .collect();
            sort(&mut ordered, Order::Ascending);
            ordered.dedup_by_key(|word| *word >> 32);
            return Self::from_ordered(ordered.len(), fill, |i| {
                let word = ordered[i];
                (K::from_storage(word >> 32), value(word as u32 as usize))
            });
        }
        let mut ordered: Vec<_> = (0..len)
            .map(|i| (u128::from(key(i).storage()) << 64) | i as u128)
            .collect();
        sort(&mut ordered, Order::Ascending);
        ordered.dedup_by_key(|word| *word >> 64);
        Self::from_ordered(ordered.len(), fill, |i| {
            let word = ordered[i];
            (
                K::from_storage((word >> 64) as u64),
                value(word as u64 as usize),
            )
        })
    }
}

/// Forward and reverse traversal of a compact tree.
pub struct Iter<'a, K: TreeKey, V: TreeValue> {
    root: &'a Root<K>,
    front: Option<LeafRun<'a, V>>,
    back: Option<LeafRun<'a, V>>,
    front_path: Option<Path<'a, K>>,
    back_path: Option<Path<'a, K>>,
    // Entries in whole leaves not yet claimed by either end.
    middle: usize,
}

impl<'a, K: TreeKey, V: TreeValue> Iter<'a, K, V> {
    #[inline(always)]
    fn fold_leaves<B>(
        &mut self,
        mut acc: B,
        mut f: impl FnMut(B, (K, V)) -> B,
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

impl<K: TreeKey, V: TreeValue> Iterator for Iter<'_, K, V> {
    type Item = (K, V);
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
impl<K: TreeKey, V: TreeValue> DoubleEndedIterator for Iter<'_, K, V> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        if let Some(entry) = self.back.as_mut().and_then(LeafRun::pop::<K, true>) {
            return Some(entry);
        }
        if self.middle == 0 {
            return self.front.as_mut()?.pop::<K, true>();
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
        back.pop::<K, true>()
    }
}
impl<K: TreeKey, V: TreeValue> ExactSizeIterator for Iter<'_, K, V> {
    fn len(&self) -> usize {
        self.middle
            + self.front.as_ref().map_or(0, LeafRun::len)
            + self.back.as_ref().map_or(0, LeafRun::len)
    }
}
impl<K: TreeKey, V: TreeValue> core::iter::FusedIterator for Iter<'_, K, V> {}

/// Ordered traversal inside a pair of key bounds.
pub struct Range<'a, K: TreeKey, V: TreeValue> {
    walk: Option<Walk<'a, K, V>>,
    stop: Bound<K>,
}

impl<K: TreeKey, V: TreeValue> Iterator for Range<'_, K, V> {
    type Item = (K, V);

    fn next(&mut self) -> Option<Self::Item> {
        let at = self.walk.as_mut()?;
        let entry = at.pop::<false>().or_else(|| {
            at.adjacent(false)?;
            at.pop::<false>()
        });
        let Some(entry) = entry else {
            self.walk = None;
            return None;
        };
        let after = match self.stop {
            Bound::Included(key) => entry.0.storage() > key.storage(),
            Bound::Excluded(key) => entry.0.storage() >= key.storage(),
            Bound::Unbounded => false,
        };
        if after {
            self.walk = None;
            return None;
        }
        Some(entry)
    }
}

impl<K: TreeKey, V: TreeValue> core::iter::FusedIterator for Range<'_, K, V> {}

impl<K: TreeKey> BTreeMap<K, ()> {
    pub(super) fn from_ordered_set32_biased(words: &[i32], fill: f32) -> Self {
        Self {
            root: Root::build_set32_biased(words, fill),
            len: words.len(),
            level: Level::new(),
            marker: PhantomData,
        }
    }
}
