//! Branch routing, ownership and splitting.
use super::{
    Branch, BranchWord, Child, Children, Leaf, MAX_CHILDREN, MIN_CHILDREN, Root, Slots, TreeKey,
};
use std::alloc::Allocator;
/// Choose the pinned Highway separator in (left_max, right_min].
pub(super) fn gap_midpoint(left_max: u64, right_min: u64) -> u64 {
    let gap = right_min - left_max;
    left_max + gap.div_ceil(2)
}

impl<K: TreeKey, A: Allocator + Clone> Root<K, A> {
    pub(super) fn leaf(&self, key: u64) -> Option<&Leaf> {
        let mut branch = match self {
            Self::Empty => return None,
            Self::Leaf(leaf) => return Some(leaf),
            Self::Branch(branch) => &**branch,
        };
        loop {
            let slot = branch.rank(key);
            match &branch.children {
                Children::Leaves(slots) => return slots[slot].as_deref(),
                Children::Branches(slots) => branch = slots[slot].as_deref()?,
            }
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> Children<K, A> {
    pub(super) fn take_only_child(&mut self) -> Root<K, A> {
        match self {
            Self::Branches(slots) => Root::Branch(slots[0].take().expect("remaining branch")),
            Self::Leaves(slots) => Root::Leaf(slots[0].take().expect("remaining leaf")),
        }
    }

    pub(super) fn first_minimum(&self) -> K::Word {
        match self {
            Self::Leaves(slots) => {
                K::Word::narrow(slots[0].as_deref().expect("live first leaf").first_key())
            }
            Self::Branches(slots) => slots[0].as_deref().expect("live first branch").minimum,
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> Branch<K, A> {
    #[inline(always)]
    pub(super) fn rank(&self, key: u64) -> usize {
        let key = K::Word::narrow(key);
        self.separators[..self.len - 1].partition_point(|&entry| entry <= key)
    }

    pub(super) fn set_minimum(&mut self, slot: usize, value: K::Word) {
        if slot == 0 {
            self.minimum = value;
        } else {
            self.separators[slot - 1] = value;
        }
    }

    /// Keep whole-node split temporaries out of the recursive insertion frame.
    #[cold]
    #[inline(never)]
    pub(super) fn insert_sibling(
        &mut self,
        at: usize,
        child: Child<K, A>,
        separator: K::Word,
        alloc: &A,
    ) -> Option<Box<Self, A>> {
        let rhs = match (&mut self.children, child) {
            (Children::Leaves(slots), Child::Leaf(child)) => {
                insert_owner(slots, self.len, at, child).map(Children::Leaves)
            }
            (Children::Branches(slots), Child::Branch(child)) => {
                insert_owner(slots, self.len, at, child).map(Children::Branches)
            }
            _ => unreachable!("children of a branch share a level"),
        };
        let before = at - 1;
        let Some(children) = rhs else {
            self.separators.copy_within(before..self.len - 1, at);
            self.separators[before] = separator;
            self.len += 1;
            return None;
        };

        let last = MAX_CHILDREN - 2;
        let overflow = if before > last {
            separator
        } else {
            let old_last = self.separators[last];
            self.separators.copy_within(before..last, at);
            self.separators[before] = separator;
            old_last
        };
        let minimum = children.first_minimum();
        let mut separators = [K::Word::MAX; MAX_CHILDREN - 1];
        let tail = &self.separators[MIN_CHILDREN..];
        separators[..tail.len()].copy_from_slice(tail);
        separators[tail.len()] = overflow;
        self.len = MIN_CHILDREN;
        self.separators[MIN_CHILDREN - 1..].fill(K::Word::MAX);
        Some(Box::new_in(
            Self {
                separators,
                children,
                len: MAX_CHILDREN + 1 - MIN_CHILDREN,
                minimum,
            },
            alloc.clone(),
        ))
    }
}

fn insert_owner<T, A: Allocator + Clone>(
    slots: &mut Slots<T, A>,
    len: usize,
    at: usize,
    child: Box<T, A>,
) -> Option<Slots<T, A>> {
    if len < MAX_CHILDREN {
        slots[at..=len].rotate_right(1);
        slots[at] = Some(child);
        return None;
    }
    let overflow = if at == MAX_CHILDREN {
        child
    } else {
        let last = slots[MAX_CHILDREN - 1].take().expect("full branch");
        slots[at..].rotate_right(1);
        slots[at] = Some(child);
        last
    };
    let mut right = core::array::from_fn(|_| None);
    for (dst, src) in right.iter_mut().zip(&mut slots[MIN_CHILDREN..]) {
        *dst = src.take();
    }
    right[MAX_CHILDREN - MIN_CHILDREN] = Some(overflow);
    Some(right)
}
