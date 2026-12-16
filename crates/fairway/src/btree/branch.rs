//! Branch routing, ownership and splitting.
use super::{
    Branch, BranchWord, Child, Children, Leaf, MAX_CHILDREN, MIN_CHILDREN, Root, Slots, TreeKey,
};
/// Choose the pinned Highway separator in (left_max, right_min].
pub(super) fn gap_midpoint(left_max: u64, right_min: u64) -> u64 {
    let gap = right_min - left_max;
    left_max + gap.div_ceil(2)
}

impl<K: TreeKey> Root<K> {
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

    pub(super) fn leaf_mut(&mut self, key: u64) -> Option<&mut Leaf> {
        let mut branch = match self {
            Self::Empty => return None,
            Self::Leaf(leaf) => return Some(leaf),
            Self::Branch(branch) => &mut **branch,
        };
        loop {
            let slot = branch.rank(key);
            match &mut branch.children {
                Children::Leaves(slots) => return slots[slot].as_deref_mut(),
                Children::Branches(slots) => branch = slots[slot].as_deref_mut()?,
            }
        }
    }
}

impl<K: TreeKey> Children<K> {
    pub(super) fn first_minimum(&self) -> K::Word {
        match self {
            Self::Leaves(slots) => {
                K::Word::narrow(slots[0].as_deref().expect("live first leaf").first_key())
            }
            Self::Branches(slots) => slots[0].as_deref().expect("live first branch").minimum,
        }
    }
}

impl<K: TreeKey> Branch<K> {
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
        child: Child<K>,
        separator: K::Word,
    ) -> Option<Box<Self>> {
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
        Some(Box::new(Self {
            separators,
            children,
            len: MAX_CHILDREN + 1 - MIN_CHILDREN,
            minimum,
        }))
    }
}

fn insert_owner<T>(slots: &mut Slots<T>, len: usize, at: usize, child: Box<T>) -> Option<Slots<T>> {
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
