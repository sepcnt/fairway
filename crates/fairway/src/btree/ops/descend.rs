//! Select children from branch separators; batched descent prefetches the next level.
use crate::btree::{
    Branch, BranchWord, Children, Leaf, Slots, TreeKey, TreeValue,
    leaf::search::{count_le, leaf_locate},
};
use fearless_simd::prelude::*;
use std::alloc::Allocator;

enum BranchTarget<S: Simd> {
    Max,
    Word32(S::u32s),
    Word64(S::i64s),
}

impl<S: Simd> BranchTarget<S> {
    #[inline(always)]
    fn new<K: TreeKey>(s: S, key: u64) -> Self {
        if key == K::Word::MAX.expand() {
            Self::Max
        } else if size_of::<K::Word>() == 4 {
            Self::Word32(S::u32s::splat(s, key as u32))
        } else {
            Self::Word64(S::i64s::splat(s, <i64 as BranchWord>::narrow(key)))
        }
    }

    #[inline(always)]
    fn rank<K: TreeKey, const MERGE: bool, const PREFETCH: bool, A: Allocator + Clone>(
        &self,
        branch: &Branch<K, A>,
    ) -> usize {
        if let Self::Word64(key) = *self
            && S::i64s::LEN == 4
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
        self.rank_with::<K, MERGE, PREFETCH, _>(branch)
    }

    #[inline(always)]
    fn rank_with<K: TreeKey, const MERGE: bool, const PREFETCH: bool, A: Allocator + Clone>(
        &self,
        branch: &Branch<K, A>,
    ) -> usize {
        match *self {
            Self::Max => branch.len - 1,
            Self::Word32(key) => {
                let words = K::Word::lanes32(&branch.separators).expect("32-bit separators");
                if S::u32s::LEN == 4 {
                    // Four independent NEON compares, then a balanced sum
                    // of the all-ones masks. Each hit contributes -1.
                    let [a, b, c, d] = words.as_chunks::<4>().0 else {
                        unreachable!("16 separators")
                    };
                    let mask = |row: &[u32; 4]| {
                        S::u32s::from_slice(key.token(), row)
                            .simd_le(key)
                            .to_vector()
                    };
                    let counts = (mask(a) + mask(b)) + (mask(c) + mask(d));
                    return (-counts.reduce_sum()) as usize;
                }
                rank_words::<S, _>(words, key)
            }
            Self::Word64(key) => {
                let words = K::Word::lanes64(&branch.separators).expect("64-bit separators");
                // Combine masks for parallel probes. On the dependent edit path
                // two independent counts avoid the shift and merge latency.
                if MERGE && S::i64s::LEN == 8 {
                    // Overlap the pointer-table lookahead with separator rank.
                    if PREFETCH {
                        prefetch_children(branch);
                    }
                    let (lo, hi) = words.split_at(8);
                    let mask = |row| {
                        S::i64s::from_slice(key.token(), row)
                            .simd_le(key)
                            .to_bitmask()
                    };
                    return (mask(lo) | (mask(hi) << 8)).count_ones() as usize;
                }
                if S::i64s::LEN == 4 {
                    // The middle separator proves the rank in one half.
                    let start = usize::from(words[7] <= key.as_slice()[0]) * 8;
                    let half = &words[start..start + 8];
                    return start + 8 - count_words(key, half, |row, bound| row.simd_gt(bound));
                }
                if S::i64s::LEN == 2 {
                    // Count directly instead of reducing eight two-lane
                    // comparison masks through a byte accumulator.
                    let target = key.as_slice()[0];
                    return words.iter().map(|&word| usize::from(word <= target)).sum();
                }
                rank_words(words, key)
            }
        }
    }
}

#[inline(always)]
fn prefetch_children<K: TreeKey, A: Allocator + Clone>(branch: &Branch<K, A>) {
    fairway_simd::prefetch_read(&branch.children);
    match &branch.children {
        Children::Branches(slots) => {
            fairway_simd::prefetch_read(&slots[7]);
            fairway_simd::prefetch_read(&slots[15]);
        }
        Children::Leaves(slots) => {
            fairway_simd::prefetch_read(&slots[7]);
            fairway_simd::prefetch_read(&slots[15]);
        }
    }
}

#[inline(always)]
fn rank_words<S: Simd, V: SimdInt<S>>(words: &[V::Element], key: V) -> usize {
    if S::u8s::LEN == 16 {
        return count_le(words, key);
    }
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

// Local edits stop at the leaf parent and need no ancestor stack.
#[inline(always)]
pub(super) fn leaf_parent_mut<K: TreeKey, S: Simd, A: Allocator + Clone>(
    simd: S,
    mut branch: &mut Branch<K, A>,
    key: u64,
) -> (&mut Branch<K, A>, usize) {
    let target = BranchTarget::new::<K>(simd, key);
    loop {
        let slot = target.rank::<K, false, false, _>(branch);
        if matches!(branch.children, Children::Leaves(_)) {
            return (branch, slot);
        }
        let Children::Branches(slots) = &mut branch.children else {
            unreachable!()
        };
        branch = slots[slot].as_deref_mut().expect("live branch");
    }
}

#[inline(always)]
pub(in crate::btree) fn route<K: TreeKey, S: Simd, A: Allocator + Clone>(
    s: S,
    mut branch: &Branch<K, A>,
    key: u64,
) -> &Leaf {
    let target = BranchTarget::new::<K>(s, key);
    // A two-child root has just one fence. Resolve it before entering
    // the dependent chain of full-width separator scans.
    let mut slot = if branch.len == 2 {
        usize::from(key >= branch.separators[0].expand())
    } else {
        target.rank::<K, true, false, _>(branch)
    };
    loop {
        match &branch.children {
            Children::Branches(slots) => branch = slots[slot].as_deref().expect("live branch"),
            Children::Leaves(slots) => return slots[slot].as_deref().expect("live leaf"),
        }
        slot = target.rank::<K, true, true, _>(branch);
    }
}

#[inline(always)]
fn leaf_child<'a, K: TreeKey, S: Simd, R, A: Allocator + Clone>(
    s: S,
    branch: &'a Branch<K, A>,
    key: u64,
    project: impl Fn(&'a Leaf, &'a Slots<Leaf, A>, usize) -> R,
) -> R {
    let Children::Leaves(slots) = &branch.children else {
        unreachable!()
    };
    let slot = BranchTarget::new::<K>(s, key).rank_with::<K, true, false, _>(branch);
    let leaf = slots[slot].as_deref().expect("live leaf");
    leaf.prefetch_keys();
    project(leaf, slots, slot)
}

#[inline(always)]
fn root_children<'a, K: TreeKey, const N: usize, A: Allocator + Clone>(
    root: &'a Branch<K, A>,
    slots: &'a Slots<Branch<K, A>, A>,
    keys: &[impl TreeKey; N],
    mask: impl Fn(u64) -> u64,
) -> [&'a Branch<K, A>; N] {
    let mut nodes = [root; N];
    for (node, &key) in nodes.iter_mut().zip(keys) {
        let key = key.storage();
        let slot = if key == K::Word::MAX.expand() {
            root.len - 1
        } else {
            mask(key).count_ones() as usize
        };
        *node = slots[slot].as_deref().expect("live branch");
    }
    nodes
}

#[inline(always)]
pub(in crate::btree) fn route_group_with<
    'a,
    K: TreeKey,
    S: Simd,
    R: Copy,
    const SHALLOW: bool,
    const FIND: bool,
    const QUERIES: usize,
    A: Allocator + Clone,
>(
    s: S,
    root: &'a Branch<K, A>,
    keys: &[impl TreeKey; QUERIES],
    project: impl Fn(&'a Leaf, &'a Slots<Leaf, A>, usize) -> R + Copy,
) -> [R; QUERIES] {
    // Reuse root separators across the group. MAX can be a real
    // fence too, so its child index must exclude padded lanes.
    let mut current = if !FIND
        && K::WIDTH == 4
        && (QUERIES == S::u32s::LEN || SHALLOW)
        && root.len - 1 <= S::u32s::LEN
        && let Children::Branches(slots) = &root.children
    {
        let words = K::Word::lanes32(&root.separators).expect("32-bit separators");
        let fences = S::u32s::from_slice(s, &words[..S::u32s::LEN]);
        root_children(
            root,
            slots,
            keys,
            #[inline(always)]
            |key| fences.simd_le(S::u32s::splat(s, key as u32)).to_bitmask(),
        )
    } else if SHALLOW
        && K::WIDTH == 8
        && S::i64s::LEN == 8
        && let Children::Branches(slots) = &root.children
    {
        let words = K::Word::lanes64(&root.separators).expect("64-bit separators");
        let lo = S::i64s::from_slice(s, &words[..8]);
        // Choose the number of comparisons once, not for each probe.
        if root.len - 1 <= 8 {
            root_children(
                root,
                slots,
                keys,
                #[inline(always)]
                |key| {
                    lo.simd_le(S::i64s::splat(s, <i64 as BranchWord>::narrow(key)))
                        .to_bitmask()
                },
            )
        } else {
            let hi = S::i64s::from_slice(s, &words[8..]);
            root_children(
                root,
                slots,
                keys,
                #[inline(always)]
                |key| {
                    let needle = S::i64s::splat(s, <i64 as BranchWord>::narrow(key));
                    lo.simd_le(needle).to_bitmask() | (hi.simd_le(needle).to_bitmask() << 8)
                },
            )
        }
    } else if FIND
        && root.len == 2
        && let Children::Branches(slots) = &root.children
    {
        let left = slots[0].as_deref().expect("live branch");
        let right = slots[1].as_deref().expect("live branch");
        let fence = root.separators[0].expand();
        fairway_simd::prefetch_read(&left.separators[0]);
        fairway_simd::prefetch_read(&right.separators[0]);
        keys.map(|key| if key.storage() < fence { left } else { right })
    } else {
        [root; QUERIES]
    };
    loop {
        if matches!(current[0].children, Children::Leaves(_)) {
            let mut result =
                [leaf_child::<K, S, R, _>(s, current[0], keys[0].storage(), project); QUERIES];
            for ((out, branch), &key) in result[1..].iter_mut().zip(&current[1..]).zip(&keys[1..]) {
                *out = leaf_child::<K, S, R, _>(s, branch, key.storage(), project);
            }
            return result;
        }
        for (branch, &key) in current.iter_mut().zip(keys) {
            let key = key.storage();
            let Children::Branches(slots) = &branch.children else {
                unreachable!()
            };
            let slot = BranchTarget::new::<K>(s, key).rank_with::<K, true, false, _>(branch);
            let next = slots[slot].as_deref().expect("live branch");
            fairway_simd::prefetch_read(&next.separators[0]);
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
    A: Allocator + Clone,
>(
    s: S,
    root: &'a Branch<K, A>,
    keys: &[u64; QUERIES],
) -> [&'a Leaf; QUERIES] {
    route_group_with::<K, S, _, false, FIND, QUERIES, _>(s, root, keys, |leaf, _, _| leaf)
}

pub(in crate::btree) trait Probe<K: TreeKey, V: TreeValue, A: Allocator + Clone> {
    fn rank(&self, branch: &Branch<K, A>, key: u64) -> usize;
    fn locate(&self, leaf: &Leaf, key: u64) -> Result<usize, usize>;
}

pub(in crate::btree) struct Scalar;

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Probe<K, V, A> for Scalar {
    #[inline(always)]
    fn rank(&self, branch: &Branch<K, A>, key: u64) -> usize {
        branch.rank(key)
    }

    #[inline(always)]
    fn locate(&self, leaf: &Leaf, key: u64) -> Result<usize, usize> {
        leaf.locate(key)
    }
}

pub(in crate::btree) struct Vector<S, const MERGE: bool = false>(pub(in crate::btree) S);

impl<K: TreeKey, V: TreeValue, S: Simd, const MERGE: bool, A: Allocator + Clone> Probe<K, V, A>
    for Vector<S, MERGE>
{
    #[inline(always)]
    fn rank(&self, branch: &Branch<K, A>, key: u64) -> usize {
        self.0.vectorize(
            #[inline(always)]
            || BranchTarget::new::<K>(self.0, key).rank_with::<K, MERGE, true, _>(branch),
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
