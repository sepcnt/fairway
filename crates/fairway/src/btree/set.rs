//! Key-only interface over the shared mutable tree.

use super::{BTreeMap, Cursor, TreeKey};
use crate::SimdSlice;
use core::ops::RangeBounds;
use std::alloc::Allocator;

mod algebra;
mod iter;
pub use algebra::{Difference, Intersection, SymmetricDifference, Union};
pub use iter::{Keys as SetIter, Range};

/// Compact ordered set sharing the mutable map's owned nodes and packed leaves.
#[derive(Clone)]
pub struct BTreeSet<K: TreeKey, A: Allocator + Clone = std::alloc::Global>(
    pub(crate) BTreeMap<K, (), A>,
);

impl<K: TreeKey> Default for BTreeSet<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: TreeKey> BTreeSet<K> {
    pub const fn new() -> Self {
        Self::new_in(std::alloc::Global)
    }
    pub fn build(keys: &[K]) -> Self {
        Self::build_in(keys, std::alloc::Global)
    }
    pub fn build_with_fill(keys: &[K], fill: f32) -> Self {
        Self::build_with_fill_in(keys, fill, std::alloc::Global)
    }
    pub fn from_sorted(keys: &[K]) -> Option<Self> {
        Self::from_sorted_in(keys, std::alloc::Global)
    }
    pub fn from_sorted_with_fill(keys: &[K], fill: f32) -> Option<Self> {
        Self::from_sorted_with_fill_in(keys, fill, std::alloc::Global)
    }
}
impl<K: TreeKey, A: Allocator + Clone> BTreeSet<K, A> {
    /// Create an empty set using the supplied allocator for its packed nodes.
    pub const fn new_in(alloc: A) -> Self {
        Self(BTreeMap::new_in(alloc))
    }
    /// Allocator for new nodes and bulk construction buffers.
    pub fn allocator(&self) -> &A {
        self.0.allocator()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn height(&self) -> usize {
        self.0.height()
    }
    /// Compare keys in this tree's traversal order.
    pub fn compare_keys(&self, left: K, right: K) -> core::cmp::Ordering {
        self.0.compare_keys(left, right)
    }

    /// Bytes in live leaf and branch allocations.
    pub fn allocated_node_bytes(&self) -> usize {
        self.0.allocated_node_bytes()
    }
    pub fn clear(&mut self) {
        self.0.clear();
    }
    pub fn swap(&mut self, other: &mut Self) {
        self.0.swap(&mut other.0);
    }
    pub fn insert(&mut self, key: K) -> bool {
        self.0.insert_unique(key, ()).is_none()
    }
    pub fn remove(&mut self, key: &K) -> bool {
        self.0.remove(key).is_some()
    }
    /// Return the matching key by value; packed keys cannot be borrowed.
    pub fn get(&self, key: &K) -> Option<K> {
        self.0.get_key_value(key).map(|(k, _)| k)
    }

    /// Remove and return the matching key.
    pub fn take(&mut self, key: &K) -> Option<K> {
        self.0.remove_entry(key).map(|(k, ())| k)
    }

    /// Insert a key, returning the previous equal key if present.
    pub fn replace(&mut self, key: K) -> Option<K> {
        self.0.insert(key, ()).map(|()| key)
    }

    /// Remove and return the smallest key.
    pub fn pop_first(&mut self) -> Option<K> {
        self.0.pop_first().map(|(k, ())| k)
    }

    /// Remove and return the largest key.
    pub fn pop_last(&mut self) -> Option<K> {
        self.0.pop_last().map(|(k, ())| k)
    }

    pub fn remove_and_next(&mut self, key: K) -> Option<K> {
        self.0.remove_and_next(key).map(|(key, ())| key)
    }
    #[inline(always)]
    pub fn contains(&self, key: &K) -> bool {
        self.0.contains_key(key)
    }
    pub fn contains_batch(&self, keys: &[K], output: &mut [bool]) {
        self.0.contains_batch(keys, output);
    }
    pub fn lower_bound(&self, key: K) -> Option<K> {
        self.0.lower_bound(key).map(|(key, ())| key)
    }
    pub fn upper_bound(&self, key: K) -> Option<K> {
        self.0.upper_bound(key).map(|(key, ())| key)
    }
    pub fn visit_lower_bounds(&self, keys: &[K], mut visitor: impl FnMut(Option<K>)) {
        self.0
            .visit_lower_bounds(keys, |entry| visitor(entry.map(|(key, ())| key)));
    }

    pub fn visit_upper_bounds(&self, keys: &[K], mut visitor: impl FnMut(Option<K>)) {
        self.0
            .visit_upper_bounds(keys, |entry| visitor(entry.map(|(key, ())| key)));
    }

    pub fn lower_bound_cursors<'a>(&'a self, keys: &[K], output: &mut [Cursor<'a, K, (), A>]) {
        self.0.lower_bound_cursors(keys, output);
    }
    pub fn lower_bound_batch(&self, keys: &[K], output: &mut [Option<K>]) {
        self.0
            .write_lower_bounds(keys, output, |c| c.entry().map(|(k, ())| k));
    }
    #[inline(always)]
    pub fn iter(&self) -> SetIter<'_, K, A> {
        iter::Keys::new(self.0.iter(), self.allocator().clone())
    }
    /// Smallest key, without allocating an iterator buffer.
    pub fn first(&self) -> Option<K> {
        self.0.first_key_value().map(|(k, _)| k)
    }
    /// Largest key, without allocating an iterator buffer.
    pub fn last(&self) -> Option<K> {
        self.0.last_key_value().map(|(k, _)| k)
    }
    /// Iterate over the keys within the given bounds.
    pub fn range(&self, bounds: impl RangeBounds<K>) -> Range<'_, K, A> {
        Range(self.0.range(bounds))
    }
    /// Pack keys in `alloc`, sorting and removing duplicates as needed.
    pub fn build_in(keys: &[K], alloc: A) -> Self {
        Self::build_with_fill_in(keys, 1.0, alloc)
    }

    pub fn build_with_fill_in(keys: &[K], fill: f32, alloc: A) -> Self {
        if let Some(tree) = Self::from_sorted_with_fill_in(keys, fill, alloc.clone()) {
            return tree;
        }
        // Highway sorts the entire storage-domain word. Its ascending order
        // is the public key order, including the signed-key encoding.
        if K::WIDTH == size_of::<u64>() {
            let mut ordered =
                crate::collect_in(keys.iter().map(|key| key.storage()), alloc.clone());
            ordered.simd_sort_unstable();
            ordered.dedup();
            return Self(BTreeMap::from_ordered(alloc, ordered.len(), fill, |i| {
                (K::from_storage(ordered[i]), ())
            }));
        }
        // The 32-bit storage word is unsigned; bias it into signed SIMD order.
        let mut ordered = crate::collect_in(
            keys.iter()
                .map(|key| (key.storage() as u32 as i32) ^ i32::MIN),
            alloc.clone(),
        );
        ordered.simd_sort_unstable();
        let unique = crate::algo::unique(&mut ordered);
        Self(BTreeMap::from_ordered_set32_biased(
            alloc,
            &ordered[..unique],
            fill,
        ))
    }

    /// Pack strictly increasing keys in `alloc`; return `None` for duplicates or disorder.
    pub fn from_sorted_in(keys: &[K], alloc: A) -> Option<Self> {
        Self::from_sorted_with_fill_in(keys, 1.0, alloc)
    }

    pub fn from_sorted_with_fill_in(keys: &[K], fill: f32, alloc: A) -> Option<Self> {
        if !keys.windows(2).all(|pair| pair[0] < pair[1]) {
            return None;
        }
        Some(Self(BTreeMap::from_ordered(alloc, keys.len(), fill, |i| {
            (keys[i], ())
        })))
    }
}
