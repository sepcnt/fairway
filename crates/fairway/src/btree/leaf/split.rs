//! Redistribute or split a packed leaf for insertion.

use crate::btree::{
    TreeKey, TreeValue,
    branch::gap_midpoint,
    leaf::{Leaf, LeafInsertion, Mode},
};

/// A nearby entry or the end of the ordered range. Hints are advisory;
/// stale or inaccurate hints fall back to normal insertion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InsertHint<K> {
    At(K),
    End,
}

pub(in crate::btree) fn redistribute_leaf_insert<K: TreeKey, V: TreeValue>(
    [left, right]: [&mut Leaf; 2],
    insert_right: bool,
    at: usize,
    key: u64,
    value: V,
) -> Option<(u64, u64)> {
    let l_mode = left.allocation_mode();
    let r_mode = right.allocation_mode();
    let total = left.len() + right.len() + 1;
    if total + l_mode.rebalance_headroom::<K, V>() + r_mode.rebalance_headroom::<K, V>()
        > l_mode.capacity::<K, V>() + r_mode.capacity::<K, V>()
    {
        return None;
    }
    let left_len = left.len();
    let insert_at = at + if insert_right { left_len } else { 0 };
    let left_keys = left.key_column();
    let right_keys = right.key_column();
    let old_slot = |index: usize| index - usize::from(index > insert_at);
    let key_at = |index: usize| {
        if index == insert_at {
            key
        } else {
            let slot = old_slot(index);
            if slot < left_len {
                left_keys.at(slot)
            } else {
                right_keys.at(slot - left_len)
            }
        }
    };

    let left_minimum = key_at(0);
    let last = key_at(total - 1);
    let left_mode_at = |end: usize| Mode::choose::<K>(left_minimum, key_at(end - 1));
    let right_mode_at = |start: usize| Mode::choose::<K>(key_at(start), last);
    let middle = total / 2;
    let bias = if insert_right && insert_at + 1 == total {
        core::cmp::Ordering::Less
    } else if !insert_right && insert_at == 0 {
        core::cmp::Ordering::Greater
    } else {
        left_mode_at(middle).cmp(&right_mode_at(middle))
    };
    let fits = |mode: Mode, count: usize| {
        count + mode.rebalance_headroom::<K, V>() <= mode.capacity::<K, V>()
    };
    let split = match bias {
        core::cmp::Ordering::Equal => middle,
        side => {
            let fill_left = side.is_lt();
            let mut lo = if fill_left { middle } else { total - middle };
            let mut hi = total - 1;
            while lo < hi {
                let probe = hi - (hi - lo) / 2;
                if if fill_left {
                    fits(left_mode_at(probe), probe)
                } else {
                    fits(right_mode_at(total - probe), probe)
                } {
                    lo = probe;
                } else {
                    hi = probe - 1;
                }
            }
            if fill_left { lo } else { total - lo }
        }
    };
    let right_minimum = key_at(split);
    let left_maximum = key_at(split - 1);
    let left_mode = Mode::choose::<K>(left_minimum, left_maximum);
    let right_mode = Mode::choose::<K>(right_minimum, last);
    if !fits(left_mode, split) || !fits(right_mode, total - split) {
        return None;
    }
    // Snapshot only after the split is known to fit. Reuse the two live
    // destinations instead of building and returning two replacement leaves.
    let old_left = left.clone();
    let old_right = right.clone();
    let plan = LeafInsertion {
        left: &old_left,
        right: Some(&old_right),
        at: insert_at,
        entry: (key, value),
    };
    left.rewrite_insert_interval::<K, V>(&plan, 0..split, left_minimum, left_mode);
    right.rewrite_insert_interval::<K, V>(&plan, split..total, right_minimum, right_mode);
    Some((left_minimum, gap_midpoint(left_maximum, right_minimum)))
}

pub(in crate::btree) fn split_leaf_insert<K: TreeKey, V: TreeValue>(
    leaf: &Leaf,
    at: usize,
    key: u64,
    value: V,
    [first, last]: [bool; 2],
) -> (Leaf, Leaf, u64) {
    let total = leaf.len() + 1;
    let old_keys = leaf.key_column();
    let key_at = |slot: usize| {
        if slot == at {
            key
        } else {
            old_keys.at(slot - usize::from(slot > at))
        }
    };
    // Preserve full leaves along monotonic insert runs. If an outlier
    // widens a half, bound that half by the raw-key capacity.
    let wide = if K::WIDTH == 4 {
        Mode::Raw32
    } else {
        Mode::Raw64
    };
    let min_capacity = wide.capacity::<K, V>();
    let mut split = if last && at + 1 == total {
        total - 1
    } else if first && at == 0 {
        1
    } else {
        total / 2
    };
    if !Leaf::can_hold::<K, V>(key_at(0), key_at(split - 1), split) {
        split = min_capacity;
    } else if !Leaf::can_hold::<K, V>(key_at(split), key_at(total - 1), total - split) {
        split = total - min_capacity;
    }

    let plan = LeafInsertion {
        left: leaf,
        right: None,
        at,
        entry: (key, value),
    };
    let mut left = Leaf::new();
    let mut right = Leaf::new();
    let first = key_at(0);
    let middle = key_at(split);
    let left_maximum = key_at(split - 1);
    let left_mode = Mode::choose::<K>(first, left_maximum);
    let right_mode = Mode::choose::<K>(middle, key_at(total - 1));
    left.rewrite_insert_interval::<K, V>(&plan, 0..split, first, left_mode);
    right.rewrite_insert_interval::<K, V>(&plan, split..total, middle, right_mode);
    (left, right, gap_midpoint(left_maximum, middle))
}
