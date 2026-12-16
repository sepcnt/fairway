//! Key-only interface over the shared mutable tree.

use super::{BTreeMap, Cursor, TreeKey};
use crate::btree::InsertHint;
use core::ops::RangeBounds;

mod iter;

/// Compact ordered set sharing the mutable map's owned nodes and packed leaves.
#[derive(Clone)]
pub struct BTreeSet<K: TreeKey>(pub(crate) BTreeMap<K, ()>);

impl<K: TreeKey> Default for BTreeSet<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: TreeKey> BTreeSet<K> {
    pub const fn new() -> Self {
        Self(BTreeMap::new())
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
    pub fn insert_hinted(&mut self, hint: InsertHint<K>, key: K) -> bool {
        self.0.insert_unique_hinted(hint, key, ()).is_none()
    }
    pub fn remove(&mut self, key: K) -> bool {
        self.0.remove(key).is_some()
    }
    pub fn remove_and_next(&mut self, key: K) -> Option<K> {
        self.0.remove_and_next(key).map(|(key, ())| key)
    }
    #[inline(always)]
    pub fn contains(&self, key: K) -> bool {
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

    pub fn lower_bound_cursors<'a>(&'a self, keys: &[K], output: &mut [Cursor<'a, K, ()>]) {
        self.0.lower_bound_cursors(keys, output);
    }
    pub fn lower_bound_batch(&self, keys: &[K], output: &mut [Option<K>]) {
        self.0
            .write_lower_bounds(keys, output, |c| c.entry().map(|(k, ())| k));
    }
    #[inline(always)]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = K> + DoubleEndedIterator + '_ {
        iter::Keys::new(self.0.iter())
    }
    pub fn range(&self, bounds: impl RangeBounds<K>) -> impl Iterator<Item = K> + '_ {
        self.0.range(bounds).map(|(key, ())| key)
    }
    pub fn build(keys: &[K]) -> Self {
        Self::build_with_fill(keys, 1.0)
    }

    pub fn build_with_fill(keys: &[K], fill: f32) -> Self {
        if let Some(tree) = Self::from_sorted_with_fill(keys, fill) {
            return tree;
        }
        // Highway sorts the entire storage-domain word. Its ascending order
        // is the public key order, including the signed-key encoding.
        if K::WIDTH == size_of::<u64>() {
            let mut ordered: Vec<u64> = keys.iter().map(|key| key.storage()).collect();
            crate::sort::sort(&mut ordered, crate::sort::Order::Ascending);
            ordered.dedup();
            return Self(BTreeMap::from_ordered(ordered.len(), fill, |i| {
                (K::from_storage(ordered[i]), ())
            }));
        }
        // The 32-bit storage word is unsigned; bias it into signed SIMD order.
        let mut ordered: Vec<i32> = keys
            .iter()
            .map(|key| (key.storage() as u32 as i32) ^ i32::MIN)
            .collect();
        crate::sort::sort(&mut ordered, crate::sort::Order::Ascending);
        let unique = crate::algo::unique(&mut ordered);
        Self(BTreeMap::from_ordered_set32_biased(
            &ordered[..unique],
            fill,
        ))
    }

    pub fn from_sorted(keys: &[K]) -> Option<Self> {
        Self::from_sorted_with_fill(keys, 1.0)
    }

    pub fn from_sorted_with_fill(keys: &[K], fill: f32) -> Option<Self> {
        if !keys.windows(2).all(|pair| pair[0] < pair[1]) {
            return None;
        }
        Some(Self(BTreeMap::from_ordered(keys.len(), fill, |i| {
            (keys[i], ())
        })))
    }
}
