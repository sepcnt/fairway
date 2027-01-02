//! Collection traits use the logical contents, not the tree layout.
use super::{BTreeMap, BTreeSet, TreeKey, TreeValue};
use core::{
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
};
use std::alloc::Allocator;

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for BTreeMap<K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self).finish()
    }
}

impl<K: TreeKey + fmt::Debug, A: Allocator + Clone> fmt::Debug for BTreeSet<K, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self).finish()
    }
}

impl<K: TreeKey, V: TreeValue + PartialEq, A: Allocator + Clone> PartialEq for BTreeMap<K, V, A> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other)
    }
}
impl<K: TreeKey, V: TreeValue + Eq, A: Allocator + Clone> Eq for BTreeMap<K, V, A> {}

impl<K: TreeKey, V: TreeValue + PartialOrd, A: Allocator + Clone> PartialOrd for BTreeMap<K, V, A> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.iter().partial_cmp(other)
    }
}
impl<K: TreeKey, V: TreeValue + Ord, A: Allocator + Clone> Ord for BTreeMap<K, V, A> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.iter().cmp(other)
    }
}

impl<K: TreeKey, A: Allocator + Clone> PartialEq for BTreeSet<K, A> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<K: TreeKey, A: Allocator + Clone> Eq for BTreeSet<K, A> {}
impl<K: TreeKey, A: Allocator + Clone> PartialOrd for BTreeSet<K, A> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<K: TreeKey, A: Allocator + Clone> Ord for BTreeSet<K, A> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

impl<K: TreeKey + Hash, V: TreeValue + Hash, A: Allocator + Clone> Hash for BTreeMap<K, V, A> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        self.iter().for_each(|entry| entry.hash(state));
    }
}

impl<K: TreeKey + Hash, A: Allocator + Clone> Hash for BTreeSet<K, A> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        self.iter().for_each(|key| key.hash(state));
    }
}

// Shared views can be formatted from a second cursor. The mutable and
// consuming views reborrow their disjoint runs instead of cloning nodes.
impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for super::Iter<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for super::Range<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K: TreeKey + fmt::Debug, V: TreeValue, A: Allocator + Clone> fmt::Debug
    for super::btree_map::Keys<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}
impl<K: TreeKey, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for super::btree_map::Values<'_, K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K: TreeKey + fmt::Debug, A: Allocator + Clone> fmt::Debug for super::SetIter<'_, K, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}
impl<K: TreeKey + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for super::btree_set::Range<'_, K, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}

impl<K: TreeKey, A: Allocator + Clone> super::Branch<K, A> {
    pub(super) fn visit_leaves(&self, visit: &mut impl FnMut(&super::Leaf)) {
        match &self.children {
            super::Children::Branches(slots) => {
                for child in slots[..self.len].iter().flatten() {
                    child.visit_leaves(visit);
                }
            }
            super::Children::Leaves(slots) => {
                for leaf in slots[..self.len].iter().flatten() {
                    visit(leaf);
                }
            }
        }
    }
}

impl<K: TreeKey + fmt::Debug, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for super::IntoIter<K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.debug_items(f, |row| row)
    }
}
impl<K: TreeKey + fmt::Debug, V: TreeValue, A: Allocator + Clone> fmt::Debug
    for super::btree_map::IntoKeys<K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug_items(f, |(k, _)| k)
    }
}
impl<K: TreeKey, V: TreeValue + fmt::Debug, A: Allocator + Clone> fmt::Debug
    for super::btree_map::IntoValues<K, V, A>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug_items(f, |(_, v)| v)
    }
}
