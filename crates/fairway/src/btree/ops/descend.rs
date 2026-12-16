//! Select children from branch separators; batched descent prefetches the next level.
use crate::btree::{Branch, BranchWord, Children, Leaf, Slots, TreeKey};
use crate::btree::{TreeValue, leaf::search::leaf_locate};
use fearless_simd::prelude::*;

pub(in crate::btree) enum BranchTarget<S: Simd> {
    Max,
    Word32(S::u32s),
    Word64(S::i64s),
}

impl<S: Simd> BranchTarget<S> {
    #[inline(always)]
    pub(in crate::btree) fn new<K: TreeKey>(s: S, key: u64) -> Self {
        if key == K::Word::MAX.expand() {
            Self::Max
        } else if size_of::<K::Word>() == 4 {
            Self::Word32(S::u32s::splat(s, key as u32))
        } else {
            Self::Word64(S::i64s::splat(s, <i64 as BranchWord>::narrow(key)))
        }
    }

    #[inline(always)]
    pub(in crate::btree) fn rank<K: TreeKey, const PREFIX: bool, const PREFETCH: bool>(
        &self,
        branch: &Branch<K>,
    ) -> usize {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Self::Word64(key) = *self
            && matches!(key.token().level(), fearless_simd::Level::Avx2(_))
        {
            let words = K::Word::lanes64(&branch.separators).expect("64-bit separators");
            let [a, b, c, d] = words.as_chunks::<4>().0 else {
                unreachable!("16 separators");
            };
            let greater = |row: &[i64; 4]| {
                S::i64s::from_slice(key.token(), row)
                    .simd_gt(key)
                    .to_bitmask()
            };
            // The separators form one sorted prefix, including the end padding.
            // Find its first greater lane without waiting for a scalar fence.
            let mask = greater(a) | (greater(b) << 4) | (greater(c) << 8) | (greater(d) << 12);
            return (mask | (1 << 16)).trailing_zeros() as usize;
        }
        self.rank_with::<K, PREFIX, true, PREFETCH>(branch)
    }

    #[inline(always)]
    pub(super) fn rank_with<
        K: TreeKey,
        const PREFIX: bool,
        const HALF: bool,
        const PREFETCH: bool,
    >(
        &self,
        branch: &Branch<K>,
    ) -> usize {
        match *self {
            Self::Max => branch.len - 1,
            Self::Word32(key) => {
                let words = K::Word::lanes32(&branch.separators).expect("32-bit separators");
                rank_words::<S, _>(words, key)
            }
            Self::Word64(key) => {
                let words = K::Word::lanes64(&branch.separators).expect("64-bit separators");
                if PREFIX && S::i64s::LEN == 8 {
                    // Overlap the pointer-table lookahead with separator rank.
                    if PREFETCH {
                        prefetch_children(branch);
                    }
                    // Sorted separators let the first greater lane replace
                    // the sum of two population counts.
                    let (lo, hi) = words.split_at(8);
                    let lo = S::i64s::from_slice(key.token(), lo)
                        .simd_gt(key)
                        .to_bitmask();
                    let hi = S::i64s::from_slice(key.token(), hi)
                        .simd_gt(key)
                        .to_bitmask();
                    return (lo | (hi << 8) | (1 << 16)).trailing_zeros() as usize;
                }
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if matches!(key.token().level(), fearless_simd::Level::Avx2(_)) {
                    if HALF {
                        // The middle separator proves the rank in one half.
                        let start = usize::from(words[7] <= key.as_slice()[0]) * 8;
                        let half = &words[start..start + 8];
                        return start + 8 - count_words(key, half, |row, bound| row.simd_gt(bound));
                    }
                    return words.len() - count_words(key, words, |row, bound| row.simd_gt(bound));
                }
                rank_words(words, key)
            }
        }
    }
}

#[inline(always)]
fn prefetch_children<K: TreeKey>(branch: &Branch<K>) {
    fearless_simd::prefetch_read(&branch.children);
    match &branch.children {
        Children::Branches(slots) => {
            fearless_simd::prefetch_read(&slots[7]);
            fearless_simd::prefetch_read(&slots[15]);
        }
        Children::Leaves(slots) => {
            fearless_simd::prefetch_read(&slots[7]);
            fearless_simd::prefetch_read(&slots[15]);
        }
    }
}

#[inline(always)]
fn rank_words<S: Simd, V: SimdInt<S>>(words: &[V::Element], key: V) -> usize {
    count_words(key, words, |row, bound| row.simd_le(bound))
}

#[inline(always)]
fn count_words<S: Simd, V: SimdInt<S>>(
    key: V,
    words: &[V::Element],
    compare: impl Fn(V, V) -> V::Mask,
) -> usize {
    let s = key.token();
    words
        .chunks_exact(V::LEN)
        .map(
            #[inline(always)]
            |separators| {
                compare(V::from_slice(s, separators), key)
                    .to_bitmask()
                    .count_ones() as usize
            },
        )
        .sum()
}

#[inline(always)]
pub(in crate::btree) fn route<K: TreeKey, S: Simd>(
    s: S,
    mut branch: &Branch<K>,
    key: u64,
) -> &Leaf {
    let target = BranchTarget::new::<K>(s, key);
    // A two-child root has just one fence. Resolve it before entering
    // the dependent chain of full-width separator scans.
    let mut slot = if branch.len == 2 {
        usize::from(key >= branch.separators[0].expand())
    } else {
        target.rank::<K, true, false>(branch)
    };
    loop {
        match &branch.children {
            Children::Branches(slots) => branch = slots[slot].as_deref().expect("live branch"),
            Children::Leaves(slots) => return slots[slot].as_deref().expect("live leaf"),
        }
        slot = target.rank::<K, true, true>(branch);
    }
}

/// Bottom-level routing context avoids rewalking the tree when a bound
/// falls just after this leaf and its successor has the same parent.
#[derive(Clone, Copy)]
pub(in crate::btree) struct LeafRoute<'a> {
    pub(in crate::btree) leaf: &'a Leaf,
    siblings: &'a Slots<Leaf>,
    slot: usize,
}

impl<'a> LeafRoute<'a> {
    #[inline(always)]
    pub(in crate::btree) fn new(leaf: &'a Leaf, siblings: &'a Slots<Leaf>, slot: usize) -> Self {
        Self {
            leaf,
            siblings,
            slot,
        }
    }

    #[inline(always)]
    pub(in crate::btree) fn successor(self) -> Option<&'a Leaf> {
        self.siblings.get(self.slot + 1)?.as_deref()
    }
}

#[inline(always)]
fn leaf_child<'a, K: TreeKey, S: Simd, R, const FIND: bool>(
    s: S,
    branch: &'a Branch<K>,
    key: u64,
    project: impl Fn(&'a Leaf, &'a Slots<Leaf>, usize) -> R,
) -> R {
    let Children::Leaves(slots) = &branch.children else {
        unreachable!()
    };
    let slot = BranchTarget::new::<K>(s, key).rank_with::<K, FIND, false, true>(branch);
    let leaf = slots[slot].as_deref().expect("live leaf");
    leaf.prefetch_header();
    project(leaf, slots, slot)
}

#[inline(always)]
pub(in crate::btree) fn route_group_with<
    'a,
    K: TreeKey,
    S: Simd,
    R: Copy,
    const FIND: bool,
    const QUERIES: usize,
>(
    s: S,
    root: &'a Branch<K>,
    keys: &[u64; QUERIES],
    project: impl Fn(&'a Leaf, &'a Slots<Leaf>, usize) -> R + Copy,
) -> [R; QUERIES] {
    let mut current = if FIND
        && root.len == 2
        && let Children::Branches(slots) = &root.children
    {
        let left = slots[0].as_deref().expect("live branch");
        let right = slots[1].as_deref().expect("live branch");
        let fence = root.separators[0].expand();
        fearless_simd::prefetch_read(&left.separators[0]);
        fearless_simd::prefetch_read(&right.separators[0]);
        keys.map(|key| if key < fence { left } else { right })
    } else {
        [root; QUERIES]
    };
    loop {
        if matches!(current[0].children, Children::Leaves(_)) {
            let mut result =
                [leaf_child::<K, S, R, FIND>(s, current[0], keys[0], project); QUERIES];
            for ((out, branch), &key) in result[1..].iter_mut().zip(&current[1..]).zip(&keys[1..]) {
                *out = leaf_child::<K, S, R, FIND>(s, branch, key, project);
            }
            return result;
        }
        for (branch, &key) in current.iter_mut().zip(keys) {
            let Children::Branches(slots) = &branch.children else {
                unreachable!()
            };
            let slot = BranchTarget::new::<K>(s, key).rank_with::<K, FIND, false, true>(branch);
            let next = slots[slot].as_deref().expect("live branch");
            fearless_simd::prefetch_read(&next.separators[0]);
            *branch = next;
        }
    }
}

#[inline(always)]
pub(in crate::btree) fn route_group<
    'a,
    K: TreeKey,
    S: Simd,
    const FIND: bool,
    const QUERIES: usize,
>(
    s: S,
    root: &'a Branch<K>,
    keys: &[u64; QUERIES],
) -> [&'a Leaf; QUERIES] {
    route_group_with::<K, S, _, FIND, QUERIES>(s, root, keys, |leaf, _, _| leaf)
}

pub(in crate::btree) trait Probe<K: TreeKey, V: TreeValue> {
    fn rank(&self, branch: &Branch<K>, key: u64) -> usize;
    fn locate(&self, leaf: &Leaf, key: u64) -> Result<usize, usize>;
}

pub(in crate::btree) struct Scalar;

impl<K: TreeKey, V: TreeValue> Probe<K, V> for Scalar {
    #[inline(always)]
    fn rank(&self, branch: &Branch<K>, key: u64) -> usize {
        branch.rank(key)
    }

    #[inline(always)]
    fn locate(&self, leaf: &Leaf, key: u64) -> Result<usize, usize> {
        leaf.locate(key)
    }
}

pub(in crate::btree) struct Vector<S, const PREFIX: bool = false>(pub(in crate::btree) S);

impl<K: TreeKey, V: TreeValue, S: Simd, const PREFIX: bool> Probe<K, V> for Vector<S, PREFIX> {
    #[inline(always)]
    fn rank(&self, branch: &Branch<K>, key: u64) -> usize {
        self.0.vectorize(
            #[inline(always)]
            || BranchTarget::new::<K>(self.0, key).rank_with::<K, PREFIX, true, true>(branch),
        )
    }

    #[inline(always)]
    fn locate(&self, leaf: &Leaf, key: u64) -> Result<usize, usize> {
        self.0.vectorize(
            #[inline(always)]
            || leaf_locate::<K, V, _>(self.0, leaf, key),
        )
    }
}
