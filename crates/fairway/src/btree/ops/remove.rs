//! Erase and rebalance directly through owned children.
use crate::btree::leaf::search::leaf_locate;
use crate::btree::ops::descend::{Probe, Vector, leaf_parent_mut};
use crate::btree::{
    Branch, BranchWord, Children, Leaf, MAX_CHILDREN, MIN_CHILDREN, Root, Slots, TreeKey,
};
use crate::btree::{TreeValue, leaf::Mode};
use fearless_simd::prelude::Simd;
use std::alloc::Allocator;

fn transfer<T, A: Allocator + Clone>(
    left: &mut Slots<T, A>,
    right: &mut Slots<T, A>,
    a: usize,
    b: usize,
    split: usize,
) {
    if split < a {
        let n = a - split;
        right[..b + n].rotate_right(n);
        for (dst, src) in right[..n].iter_mut().zip(&mut left[split..a]) {
            *dst = src.take();
        }
    } else if split > a {
        let n = split - a;
        for (dst, src) in left[a..split].iter_mut().zip(&mut right[..n]) {
            *dst = src.take();
        }
        right[..b].rotate_left(n);
    }
}

fn append<T, A: Allocator + Clone>(
    left: &mut Slots<T, A>,
    right: &mut Slots<T, A>,
    a: usize,
    b: usize,
) {
    for (dst, src) in left[a..a + b].iter_mut().zip(&mut right[..b]) {
        *dst = src.take();
    }
}

#[derive(Default)]
struct Edit {
    resized: bool,
    rebased: bool,
}

impl Edit {
    fn stable(&self) -> bool {
        !self.resized && !self.rebased
    }
}

impl<K: TreeKey, A: Allocator + Clone> Branch<K, A> {
    fn remove_child(&mut self, slot: usize) {
        fn remove<T, A: Allocator + Clone>(slots: &mut Slots<T, A>, slot: usize, len: usize) {
            slots[slot..len].rotate_left(1);
            slots[len - 1] = None;
        }
        match &mut self.children {
            Children::Branches(slots) => remove(slots, slot, self.len),
            Children::Leaves(slots) => remove(slots, slot, self.len),
        }
        self.len -= 1;
        if self.len != 0 {
            if slot == 0 {
                self.minimum = self.children.first_minimum();
            }
            let fence = slot.saturating_sub(1);
            self.separators.copy_within(fence + 1..self.len, fence);
            self.separators[self.len - 1] = K::Word::MAX;
        }
    }

    fn absorb(&mut self, mut right: Self) {
        let (a, b) = (self.len, right.len);
        match (&mut self.children, &mut right.children) {
            (Children::Branches(l), Children::Branches(r)) => append(l, r, a, b),
            (Children::Leaves(l), Children::Leaves(r)) => append(l, r, a, b),
            _ => unreachable!("siblings share a level"),
        }
        self.separators[a - 1] = right.minimum;
        self.separators[a..a + b - 1].copy_from_slice(&right.separators[..b - 1]);
        self.len = a + b;
    }

    fn redistribute_branches(left: &mut Self, right: &mut Self) {
        let (a, b) = (left.len, right.len);
        let split = (a + b) / 2;
        let mut fences = [K::Word::MAX; 2 * MAX_CHILDREN - 1];
        fences[..a - 1].copy_from_slice(&left.separators[..a - 1]);
        fences[a - 1] = right.minimum;
        fences[a..a + b - 1].copy_from_slice(&right.separators[..b - 1]);
        match (&mut left.children, &mut right.children) {
            (Children::Branches(l), Children::Branches(r)) => transfer(l, r, a, b, split),
            (Children::Leaves(l), Children::Leaves(r)) => transfer(l, r, a, b, split),
            _ => unreachable!("siblings share a level"),
        }
        left.len = split;
        right.len = a + b - split;
        right.minimum = right.children.first_minimum();
        left.separators[..split - 1].copy_from_slice(&fences[..split - 1]);
        left.separators[split - 1..].fill(K::Word::MAX);
        right.separators[..right.len - 1].copy_from_slice(&fences[split..a + b - 1]);
        right.separators[right.len - 1..].fill(K::Word::MAX);
    }

    #[cold]
    pub(super) fn repair_branch(&mut self, slot: usize, child_len: usize) {
        if child_len == 0 {
            self.remove_child(slot);
            return;
        }
        if self.len == 1 || child_len >= MIN_CHILDREN {
            return;
        }
        let Children::Branches(slots) = &mut self.children else {
            unreachable!()
        };
        let prefer_left = slot + 1 == self.len
            || (slot != 0
                && child_len + slots[slot + 1].as_ref().expect("right sibling").len > MAX_CHILDREN
                && child_len + slots[slot - 1].as_ref().expect("left sibling").len <= MAX_CHILDREN);
        let left_slot = slot - usize::from(prefer_left);
        let [a, b] = slots
            .get_disjoint_mut([left_slot, left_slot + 1])
            .expect("valid sibling slots");
        let a = a.as_deref_mut().expect("left sibling");
        let right_len = b.as_ref().expect("right sibling").len;
        if a.len + right_len <= MAX_CHILDREN {
            a.absorb(*b.take().expect("right sibling"));
            self.remove_child(left_slot + 1);
        } else {
            let b = b.as_deref_mut().expect("right sibling");
            Self::redistribute_branches(a, b);
            self.separators[left_slot] = b.minimum;
        }
    }

    fn repair_leaf<V: TreeValue>(&mut self, slot: usize, child_len: usize) {
        let leftmost = slot.saturating_sub(1);
        let end = (slot + 1).min(self.len - 1);
        for left in (leftmost..end).rev() {
            let Children::Leaves(slots) = &mut self.children else {
                unreachable!()
            };
            let (a, b) = slots.split_at_mut(left + 1);
            let a_leaf = a[left].as_deref_mut().expect("left leaf");
            let b_leaf = b[0].as_deref().expect("right leaf");
            if a_leaf.len() == 0 {
                core::mem::swap(&mut a[left], &mut b[0]);
            } else if b_leaf.len() != 0 {
                let count = a_leaf.len() + b_leaf.len();
                if count > Mode::Offset16.capacity::<K, V>() {
                    continue;
                }
                // If the two leaf minima are already too far apart,
                // decoding the right endpoint cannot make the pair fit.
                let first = a_leaf.first_key();
                let max_span = if K::WIDTH == 4 {
                    if count <= Mode::Raw32.capacity::<K, V>() {
                        u64::MAX
                    } else {
                        u64::from(u16::MAX)
                    }
                } else if count <= Mode::Raw64.capacity::<K, V>() {
                    u64::MAX
                } else if count <= Mode::Offset32.capacity::<K, V>() {
                    u64::from(u32::MAX)
                } else {
                    u64::from(u16::MAX)
                };
                if b_leaf.first_key() - first > max_span {
                    continue;
                }
                let last = b_leaf.key(b_leaf.len() - 1);
                if last - first > max_span {
                    continue;
                }
                a_leaf.append_leaf::<K, V>(b_leaf, last);
            }
            let minimum =
                K::Word::narrow(slots[left].as_deref().expect("surviving leaf").first_key());
            self.remove_child(left + 1);
            self.set_minimum(left, minimum);
            return;
        }
        if child_len == 0 {
            self.remove_child(slot);
        }
    }

    fn edit_since(&self, len: usize, minimum: K::Word) -> Edit {
        Edit {
            resized: self.len != len,
            rebased: self.minimum != minimum,
        }
    }

    fn erase_at<V: TreeValue, R>(
        &mut self,
        rank: &impl Fn(&Self) -> usize,
        take: impl FnOnce(&mut Leaf) -> Option<(bool, R)>,
    ) -> Option<(R, Edit)> {
        let slot = rank(self);
        match &mut self.children {
            Children::Leaves(slots) => {
                let leaf = slots[slot].as_deref_mut().expect("live leaf");
                let (first_removed, value) = take(leaf)?;
                let len = leaf.len();
                let repair = leaf.needs_repair(len);
                if !repair && (!first_removed || slot != 0) {
                    // An ordinary erase can only raise the right leaf's
                    // minimum, so the existing routing fence stays valid.
                    return Some((value, Edit::default()));
                }
                let minimum =
                    (first_removed && len != 0).then(|| K::Word::narrow(leaf.first_key()));
                let (before_len, before_min) = (self.len, self.minimum);
                if let Some(minimum) = minimum {
                    self.set_minimum(slot, minimum);
                }
                if repair {
                    self.repair_leaf::<V>(slot, len);
                }
                Some((value, self.edit_since(before_len, before_min)))
            }
            Children::Branches(slots) => {
                let branch = slots[slot].as_deref_mut().expect("live branch");
                let (value, edit) = branch.erase_at::<V, R>(rank, take)?;
                if edit.stable() {
                    return Some((value, edit));
                }
                let (len, minimum) = (branch.len, branch.minimum);
                let (before_len, before_min) = (self.len, self.minimum);
                if len != 0 && edit.rebased {
                    self.set_minimum(slot, minimum);
                }
                if edit.resized {
                    self.repair_branch(slot, len);
                }
                Some((value, self.edit_since(before_len, before_min)))
            }
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> Root<K, A> {
    pub(in crate::btree) fn erase<V: TreeValue>(
        &mut self,
        level: fearless_simd::Level,
        key: K,
    ) -> Option<V> {
        let key = key.storage();
        fairytile::select_simd!(
            s,
            level = level,
            simd => {
                let local = s.vectorize(#[inline(always)] || self.erase_in_leaf(s, key));
                local.unwrap_or_else(|()| self.erase_with(key, s))
            },
            scalar => self.erase_at::<V, _>(
                |branch| branch.rank(key),
                |leaf| {
                    let at = leaf.locate(key).ok()?;
                    Some((at == 0, leaf.remove::<K, V>(at)))
                },
            ),
        )
    }

    // A deletion that neither underflows nor raises its parent's minimum
    // can finish in the leaf, without retaining the ancestor stack.
    #[inline(always)]
    fn erase_in_leaf<V: TreeValue, S: Simd>(&mut self, simd: S, key: u64) -> Result<Option<V>, ()> {
        let Self::Branch(branch) = self else {
            return Err(());
        };
        let (branch, slot) = leaf_parent_mut(simd, branch, key);
        let Children::Leaves(slots) = &mut branch.children else {
            unreachable!()
        };
        let leaf = slots[slot].as_deref_mut().expect("live leaf");
        let repair = leaf.needs_repair(leaf.len() - 1);
        // A merge removes at most one child. Only a parent that could
        // underflow needs the ancestor stack for an interior erase.
        if repair && branch.len <= MIN_CHILDREN {
            return Err(());
        }
        let removed = if size_of::<V>() == 0
            && let Some(hit) = leaf.edit_set_key::<K, S, false>(simd, key)
        {
            hit.then(V::default)
        } else if size_of::<V>() != 0 && key > leaf.first_key() {
            leaf.erase_packed::<K, V, S>(simd, key)
        } else {
            let Ok(at) = leaf_locate::<K, V, _>(simd, leaf, key) else {
                return Ok(None);
            };
            if at == 0 && (slot == 0 || repair) {
                return Err(());
            }
            Some(leaf.remove::<K, V>(at))
        };
        if repair && removed.is_some() {
            let len = leaf.len();
            branch.repair_leaf::<V>(slot, len);
        }
        Ok(removed)
    }

    // Structural edits and a single-leaf root can use the same packed
    // column shift as a local edit unless the leaf needs rebasing.
    fn erase_with<V: TreeValue, S: Simd>(&mut self, key: u64, s: S) -> Option<V> {
        let probe = Vector::<_, true>(s);
        self.erase_at::<V, _>(
            |branch| Probe::<K, V, A>::rank(&probe, branch, key),
            |leaf| {
                s.vectorize(
                    #[inline(always)]
                    || {
                        if size_of::<V>() != 0 && key > leaf.first_key() {
                            return leaf
                                .erase_packed::<K, V, S>(s, key)
                                .map(|value| (false, value));
                        }
                        let at = leaf_locate::<K, V, _>(s, leaf, key).ok()?;
                        Some((at == 0, leaf.remove::<K, V>(at)))
                    },
                )
            },
        )
    }

    // An extreme key is known by position. Take it on the only descent,
    // then share the usual separator repair and root collapse on the way up.
    pub(in crate::btree) fn pop_edge<V: TreeValue, const BACK: bool>(&mut self) -> Option<(K, V)> {
        self.erase_at::<V, _>(
            |branch| if BACK { branch.len - 1 } else { 0 },
            |leaf| {
                let at = if BACK { leaf.len() - 1 } else { 0 };
                let key = K::from_storage(leaf.key(at));
                Some((at == 0, (key, leaf.remove::<K, V>(at))))
            },
        )
    }

    pub(in crate::btree) fn erase_at<V: TreeValue, R>(
        &mut self,
        rank: impl Fn(&Branch<K, A>) -> usize,
        take: impl FnOnce(&mut Leaf) -> Option<(bool, R)>,
    ) -> Option<R> {
        let (value, edit) = match self {
            Self::Empty => return None,
            Self::Leaf(leaf) => {
                let (_, value) = take(leaf)?;
                if leaf.len() == 0 {
                    *self = Self::Empty;
                }
                return Some(value);
            }
            Self::Branch(branch) => branch.erase_at::<V, R>(&rank, take)?,
        };
        if !edit.resized {
            return Some(value);
        }
        self.collapse();
        Some(value)
    }

    pub(super) fn collapse(&mut self) {
        while let Self::Branch(branch) = self {
            match branch.len {
                0 => *self = Self::Empty,
                1 => *self = branch.children.take_only_child(),
                _ => break,
            }
        }
    }
}
