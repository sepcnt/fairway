//! Filter in key order while reusing the packed leaves.
use super::bulk::Leaves;
use crate::btree::{BTreeMap, BTreeSet, Leaf, TreeKey, TreeValue};
use std::alloc::Allocator;

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    /// Visit entries in ascending key order, keeping those for which
    /// `f` returns true. The value can be updated in place.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut counts = BTreeMap::from([(1u32, 2), (2, 4), (3, 5)]);
    /// counts.retain(|&k, v| {
    ///     *v += 1;
    ///     k % 2 != 0
    /// });
    /// assert_eq!(counts, BTreeMap::from([(1, 3), (3, 6)]));
    /// ```
    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        // Record decisions, not entries. Until user code returns, all leaves
        // and separators remain intact, including on a predicate panic.
        let mut keep = Vec::with_capacity_in(self.len, self.alloc.clone());
        let mut len = 0;
        self.iter_mut().for_each(|(k, v)| {
            let yes = f(&k, v);
            len += usize::from(yes);
            keep.push(yes);
        });
        if len == self.len {
            return;
        }
        if len == 0 {
            self.clear();
            return;
        }
        let mut leaves = Leaves::<K, A>::new(self.alloc.clone());
        let mut flags = keep.as_slice();
        self.root.drain_leaves(|mut leaf: Box<Leaf, A>| {
            let (mask, rest) = flags.split_at(leaf.len());
            flags = rest;
            leaf.compact::<K, V>(mask);
            if leaf.len() != 0 {
                leaves.pack::<V>(leaf);
            }
        });
        self.root = leaves.finish();
        self.len = len;
    }
}

impl<K: TreeKey, A: Allocator + Clone> BTreeSet<K, A> {
    /// Keep the keys for which `f` returns true, visiting each key in order.
    pub fn retain(&mut self, mut f: impl FnMut(&K) -> bool) {
        self.0.retain(|key, ()| f(key));
    }
}
