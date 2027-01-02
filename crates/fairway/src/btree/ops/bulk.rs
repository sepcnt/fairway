//! Move packed leaves in key order. Only a leaf straddling a split needs
//! new columns; joining disjoint ranges does not decode individual rows.
use super::build::Level;
use crate::btree::{
    BTreeMap, BTreeSet, Branch, BranchWord, Children, Leaf, Root, TreeKey, TreeValue,
    branch::gap_midpoint,
};
use core::mem;
use std::alloc::Allocator;

pub(super) struct Leaves<K: TreeKey, A: Allocator + Clone>(Level<K::Word, Leaf, A>);

impl<K: TreeKey, A: Allocator + Clone> Leaves<K, A> {
    pub(super) fn new(alloc: A) -> Self {
        Self(Vec::new_in(alloc))
    }

    fn push(&mut self, leaf: Box<Leaf, A>) {
        let first = leaf.first_key();
        let fence = self.0.last().map_or(first, |(_, _, prev)| {
            gap_midpoint(prev.key(prev.len() - 1), first)
        });
        self.0
            .push((K::Word::narrow(first), K::Word::narrow(fence), leaf));
    }

    pub(super) fn pack<V: TreeValue>(&mut self, leaf: Box<Leaf, A>) {
        if let Some((_, _, prev)) = self.0.last_mut() {
            let last = leaf.key(leaf.len() - 1);
            if Leaf::can_hold::<K, V>(prev.first_key(), last, prev.len() + leaf.len()) {
                prev.append_leaf::<K, V>(&leaf, last);
                return;
            }
        }
        self.push(leaf);
    }

    pub(super) fn finish(mut self) -> Root<K, A> {
        match self.0.len() {
            0 => Root::Empty,
            1 => Root::Leaf(self.0.pop().unwrap().2),
            _ => Root::from_level(self.0),
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> Root<K, A> {
    pub(super) fn drain_leaves(&mut self, mut visit: impl FnMut(Box<Leaf, A>)) {
        match mem::replace(self, Root::Empty) {
            Root::Empty => {}
            Root::Leaf(leaf) => visit(leaf),
            Root::Branch(mut branch) => branch.drain_leaves(&mut visit),
        }
    }
}

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> BTreeMap<K, V, A> {
    /// Keep keys less than `key` and return all entries with keys greater than or equal to it.
    /// Only the boundary path is split; the returned tree’s length is counted by leaf.
    ///
    /// ```
    /// use fairway::btree::BTreeMap;
    /// let mut map = BTreeMap::from([(2u32, 20), (5, 50), (9, 90)]);
    /// let mut upper = map.split_off(&5);
    /// assert!(upper.keys().eq([5, 9]));
    /// upper.insert(2, 22);
    /// map.append(&mut upper);
    /// assert_eq!(map[&2], 22);
    /// assert!(upper.is_empty());
    /// ```
    pub fn split_off(&mut self, key: &K) -> Self {
        let mut upper = Self::new_in(self.alloc.clone());
        let cut = key.storage();
        upper.root = match &mut self.root {
            Root::Empty => return upper,
            Root::Leaf(leaf) => {
                if cut <= leaf.first_key() {
                    return mem::replace(self, upper);
                }
                let Some(right) = leaf.split_off::<K, V, A>(cut, &self.alloc) else {
                    return upper;
                };
                Root::Leaf(right)
            }
            Root::Branch(branch) => {
                if cut <= branch.minimum.expand() {
                    return mem::replace(self, upper);
                }
                let Some(mut right) = branch.split_off::<V>(cut, &self.alloc) else {
                    return upper;
                };
                // Repair can merge the last two children. Do it before
                // allocating a root that would immediately collapse.
                branch.fix_border(true);
                right.fix_border(false);
                if right.len == 1 {
                    let mut root = right.children.take_only_child();
                    root.collapse();
                    root
                } else {
                    Root::Branch(Box::new_in(right, self.alloc.clone()))
                }
            }
        };
        upper.level = self.level;
        upper.len = match &upper.root {
            Root::Leaf(leaf) => leaf.len(),
            Root::Branch(branch) => branch.entries(),
            Root::Empty => unreachable!(),
        };
        self.len -= upper.len;
        self.root.collapse();
        upper
    }

    /// Move all entries from `other` into this map. On duplicate keys the
    /// value from `other` wins. Afterwards `other` is empty. Disjoint ranges
    /// reuse their leaves. Overlapping ranges merge into a sorted buffer.
    /// Each map keeps its allocator for new allocations. Moved nodes still
    /// own the allocator that created them.
    pub fn append(&mut self, other: &mut Self) {
        let Some((other_first, _)) = other.first_key_value() else {
            return;
        };
        let Some((first, _)) = self.first_key_value() else {
            self.swap_contents(other);
            return;
        };
        if self.last_key_value().unwrap().0 < other_first {
            self.join(other);
        } else if other.last_key_value().unwrap().0 < first {
            self.swap_contents(other);
            self.join(other);
        } else {
            let mut merged = Vec::with_capacity_in(self.len + other.len, self.alloc.clone());
            let mut a = self.iter();
            let mut b = other.iter();
            let mut left = a.next();
            let mut right = b.next();
            while let (Some((ka, va)), Some((kb, vb))) = (left, right) {
                if ka < kb {
                    merged.push((ka, *va));
                    left = a.next();
                } else {
                    merged.push((kb, *vb));
                    if ka == kb {
                        left = a.next();
                    }
                    right = b.next();
                }
            }
            merged.extend(
                left.into_iter()
                    .chain(a)
                    .chain(right)
                    .chain(b)
                    .map(|(k, &v)| (k, v)),
            );
            // Release the source nodes before allocating the packed output.
            self.clear();
            other.clear();
            *self = Self::from_ordered(self.alloc.clone(), merged.len(), 1.0, |i| merged[i]);
        }
    }

    // Boxes carry their own allocators. Moving nodes must not exchange the
    // allocators used for future insertions into either collection.
    fn swap_contents(&mut self, other: &mut Self) {
        mem::swap(&mut self.root, &mut other.root);
        mem::swap(&mut self.len, &mut other.len);
        mem::swap(&mut self.level, &mut other.level);
    }

    fn join(&mut self, other: &mut Self) {
        let mut leaves = Leaves::<K, A>::new(self.alloc.clone());
        self.root.drain_leaves(|leaf| leaves.push(leaf));
        other.root.drain_leaves(|leaf| leaves.pack::<V>(leaf));
        self.root = leaves.finish();
        self.len += mem::take(&mut other.len);
    }
}

impl<K: TreeKey, A: Allocator + Clone> BTreeSet<K, A> {
    /// Keep elements less than `value` and return the rest, including `value` if present.
    pub fn split_off(&mut self, value: &K) -> Self {
        Self(self.0.split_off(value))
    }
    /// Move the elements of `other` into this set, leaving `other` empty.
    pub fn append(&mut self, other: &mut Self) {
        self.0.append(&mut other.0);
    }
}
impl<K: TreeKey, A: Allocator + Clone> Branch<K, A> {
    fn drain_leaves(&mut self, visit: &mut impl FnMut(Box<Leaf, A>)) {
        match &mut self.children {
            Children::Leaves(slots) => {
                for slot in &mut slots[..self.len] {
                    visit(slot.take().unwrap());
                }
            }
            Children::Branches(slots) => {
                for slot in &mut slots[..self.len] {
                    slot.take().unwrap().drain_leaves(visit);
                }
            }
        }
    }
}

// Split only the search path. A fence can fall in a gap, so the routed
// child can belong entirely to either side.
#[inline(always)]
fn divide<T, A: Allocator + Clone>(
    slots: &mut crate::btree::Slots<T, A>,
    len: usize,
    at: usize,
    move_whole: bool,
    split: impl FnOnce(&mut T) -> Option<Box<T, A>>,
) -> (usize, crate::btree::Slots<T, A>, usize) {
    let mut right = core::array::from_fn(|_| None);
    let mut n = 0;
    let left = if move_whole {
        at
    } else {
        right[0] = split(slots[at].as_deref_mut().unwrap());
        n = usize::from(right[0].is_some());
        at + 1
    };
    right[n..n + len - left].swap_with_slice(&mut slots[left..len]);
    (left, right, n + len - left)
}

impl<K: TreeKey, A: Allocator + Clone> Branch<K, A> {
    fn split_off<V: TreeValue>(&mut self, key: u64, alloc: &A) -> Option<Self> {
        let at = self.rank(key);
        let (left, children, len) = match &mut self.children {
            Children::Leaves(slots) => {
                let whole = slots[at].as_ref().unwrap().first_key() >= key;
                let (left, right, len) = divide(slots, self.len, at, whole, |leaf| {
                    leaf.split_off::<K, V, A>(key, alloc)
                });
                (left, Children::Leaves(right), len)
            }
            Children::Branches(slots) => {
                let whole = slots[at].as_ref().unwrap().minimum.expand() >= key;
                let (left, right, len) = divide(slots, self.len, at, whole, |branch| {
                    branch
                        .split_off::<V>(key, alloc)
                        .map(|node| Box::new_in(node, alloc.clone()))
                });
                (left, Children::Branches(right), len)
            }
        };
        if len == 0 {
            return None;
        }
        let mut separators = [K::Word::MAX; crate::btree::MAX_CHILDREN - 1];
        separators[..len - 1].copy_from_slice(&self.separators[self.len - len..self.len - 1]);
        self.separators[left - 1..].fill(K::Word::MAX);
        self.len = left;
        Some(Self {
            minimum: children.first_minimum(),
            children,
            len,
            separators,
        })
    }

    fn entries(&self) -> usize {
        match &self.children {
            Children::Leaves(slots) => slots[..self.len]
                .iter()
                .map(|slot| slot.as_ref().unwrap().len())
                .sum(),
            Children::Branches(slots) => slots[..self.len]
                .iter()
                .map(|slot| slot.as_ref().unwrap().entries())
                .sum(),
        }
    }

    // A single-child node has no sibling for its own children. Give it
    // one before descending; on return handle a merge from below.
    fn fix_border(&mut self, back: bool) {
        let Children::Branches(slots) = &self.children else {
            return;
        };
        let edge = |len| if back { len - 1 } else { 0 };
        let i = edge(self.len);
        if slots[i].as_ref().unwrap().len == 1 {
            self.repair_branch(i, 1);
        }
        let i = edge(self.len);
        let Children::Branches(slots) = &mut self.children else {
            unreachable!()
        };
        let child = slots[i].as_deref_mut().unwrap();
        child.fix_border(back);
        let n = child.len;
        self.repair_branch(i, n);
    }
}
