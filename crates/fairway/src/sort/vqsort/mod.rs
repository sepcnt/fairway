//! Highway vqsort-inl.h: recursion, selection and scalar fallbacks.
pub(super) mod heap;
pub(super) mod partition;
pub(super) mod pivot;
use super::{
    Key, Order, sorting_networks,
    traits::{BaseCase, KeyLane},
};
use core::cmp::Ordering::{self, Equal, Greater, Less};
use fearless_simd::prelude::*;
use pivot::{Pivot, State};
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Settled {
    Neither,
    Left,
    Right,
}

pub(super) struct Split {
    pub(super) bound: usize,
    pub(super) settled: Settled,
}

// If the pivot places every key on the left, retry at its predecessor.
// A split at zero or a pivot with no predecessor finishes this range.
#[inline(always)]
pub(super) fn partition_at<T, P: Copy>(
    keys: &mut [T],
    mut pivot: P,
    partition: impl Fn(&mut [T], P) -> usize,
    predecessor: impl Fn(P) -> Option<P>,
) -> Option<usize> {
    loop {
        let bound = partition(keys, pivot);
        if bound != keys.len() {
            return (bound != 0).then_some(bound);
        }
        pivot = predecessor(pivot)?;
    }
}

#[derive(Clone, Copy)]
struct Range {
    start: usize,
    end: usize,
    budget: u32,
}

// Each pending child consumes one level of the partition budget. Deferring
// the larger child also bounds pending depth by the number of index bits.
const PENDING_CAPACITY: usize = if heap::RECURSION_BUDGET < usize::BITS {
    heap::RECURSION_BUDGET as usize
} else {
    usize::BITS as usize
};
const _: () = assert!(heap::RECURSION_BUDGET <= u8::MAX as u32);

struct PendingRanges {
    bounds: [(usize, usize); PENDING_CAPACITY],
    budgets: [u8; PENDING_CAPACITY],
}

impl PendingRanges {
    #[inline(always)]
    fn put(&mut self, index: usize, range: Range) {
        self.bounds[index] = (range.start, range.end);
        self.budgets[index] = range.budget as u8;
    }

    #[inline(always)]
    fn at(&self, index: usize) -> Range {
        let (start, end) = self.bounds[index];
        Range {
            start,
            end,
            budget: u32::from(self.budgets[index]),
        }
    }
}

#[inline(always)]
pub(super) fn recurse<T>(
    keys: &mut [T],
    rank: Option<usize>,
    base_case_len: usize,
    base_case: impl Fn(&mut [T]),
    split: impl Fn(&mut [T], &mut State, Option<usize>) -> Option<Split>,
    compare: impl Fn(&T, &T) -> Ordering,
) {
    if keys.len() <= base_case_len {
        if keys.len() > 1 {
            base_case(keys);
        }
        return;
    }

    if let Some(mut rank) = rank {
        let mut random = State::load();
        let mut current = keys;
        let mut budget = heap::RECURSION_BUDGET;
        loop {
            if current.len() <= base_case_len {
                if current.len() > 1 {
                    base_case(current);
                }
                break;
            }
            if budget == 0 {
                heap::sort_by(current, compare);
                break;
            }
            let Some(Split { bound, settled }) = split(current, &mut random, Some(rank)) else {
                break;
            };
            if rank < bound {
                if settled == Settled::Left {
                    break;
                }
                current = &mut current[..bound];
            } else {
                if settled == Settled::Right {
                    break;
                }
                current = &mut current[bound..];
                rank -= bound;
            }
            budget -= 1;
        }
        random.save();
        return;
    }

    let mut current = Range {
        start: 0,
        end: keys.len(),
        budget: heap::RECURSION_BUDGET,
    };
    let mut pending = PendingRanges {
        bounds: [(0, 0); PENDING_CAPACITY],
        budgets: [0; PENDING_CAPACITY],
    };
    let mut n_pending = 0;
    let mut random = State::load();
    loop {
        let xs = &mut keys[current.start..current.end];
        if xs.len() <= base_case_len {
            if xs.len() > 1 {
                base_case(xs);
            }
        } else if current.budget == 0 {
            heap::sort_by(xs, &compare);
        } else if let Some(Split { bound, settled }) = split(xs, &mut random, None) {
            let left = Range {
                start: current.start,
                end: current.start + bound,
                budget: current.budget - 1,
            };
            let right = Range {
                start: left.end,
                end: current.end,
                budget: left.budget,
            };
            if settled == Settled::Left {
                current = right;
                continue;
            }
            if settled == Settled::Right {
                current = left;
                continue;
            }
            // Defer the larger child: the stack grows only as the
            // current range shrinks by at least half.
            let (small, large) = if bound <= xs.len() - bound {
                (left, right)
            } else {
                (right, left)
            };
            pending.put(n_pending, large);
            n_pending += 1;
            current = small;
            continue;
        }
        if n_pending == 0 {
            break;
        }
        n_pending -= 1;
        current = pending.at(n_pending);
    }
    random.save();
}

#[inline(always)]
pub(super) fn recurse_lanes<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    L: BaseCase<S, V>,
    const CHUNK: usize,
    const GROUP: u32,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
    rank: Option<usize>,
    // Pass the concrete closure so its vector operations inline into split_range.
    partition: impl Fn(&mut [V::Element], V::Element) -> usize + Copy,
) {
    if keys.len() == V::LEN {
        let mut row = [V::from_slice(s, keys)];
        sorting_networks::tile_network::<S, V, 1, DESC>(&mut row);
        row[0].store_slice(keys);
        return;
    }
    recurse(
        keys,
        rank,
        L::MAX_LEN,
        #[inline(always)]
        |xs| sort_base_case::<S, V, L, DESC>(s, xs),
        #[inline(always)]
        |xs, random, rank| split_range::<S, V, CHUNK, GROUP, DESC>(s, xs, random, rank, partition),
        #[inline(always)]
        |a, b| if DESC { b.cmp(a) } else { a.cmp(b) },
    );
}

// The scheduler carries only slices, scalar keys and the pivot state.
// Keep the unrolled partition and sorting networks in separate target frames.
#[inline(never)]
fn split_range<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    const CHUNK: usize,
    const GROUP: u32,
    const DESC: bool,
>(
    s: S,
    xs: &mut [V::Element],
    random: &mut pivot::State,
    rank: Option<usize>,
    partition: impl Fn(&mut [V::Element], V::Element) -> usize,
) -> Option<Split> {
    s.vectorize(
        #[inline(always)]
        || {
            let outcome = pivot::choose_pivot::<S, V, CHUNK, GROUP, DESC>(s, xs, random, rank);
            let (pivot, settled) = match outcome {
                Pivot::Done => return None,
                Pivot::Normal(value) => (value.boundary::<DESC, GROUP>(), Settled::Neither),
                Pivot::First(value) => (value, Settled::Left),
                Pivot::BeforeLast(value) => (value, Settled::Right),
            };
            let bound = partition_at(xs, pivot, partition, V::Element::predecessor::<DESC, GROUP>)?;
            Some(Split { bound, settled })
        },
    )
}

// Keep the large base-case network out of the partition driver. Only a
// token and slice cross this boundary; vector values live inside it.
#[inline(never)]
pub(super) fn sort_base_case<
    S: Simd,
    V: SimdBase<S, Element: KeyLane>,
    L: BaseCase<S, V>,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
) {
    s.vectorize(
        #[inline(always)]
        move || L::sort::<DESC>(s, keys),
    );
}

/// Sort in place, without allocating or guaranteeing stable ties.
pub fn sort_unstable_in<T: Key>(keys: &mut [T], order: Order) {
    // Large integer slices with a checked one-byte domain do not need partitions.
    if keys.len() >= 16_384 && T::sort_counted(keys, order) {
        return;
    }
    if !T::vector_sort(keys, order) && !T::small_sort(keys, order) {
        sort_impl(
            keys,
            |a, b| T::compare(a, b, order),
            |xs| T::small_sort(xs, order),
            |xs, p| T::block_partition(xs, p, order),
        );
    }
}

/// Partition in place around the caller's pivot. Returns the first key that
/// follows the pivot in `order`; keys equal to the pivot belong on the left.
pub fn partition_by_pivot<T: Key>(keys: &mut [T], pivot: T, order: Order) -> usize {
    if let Some(right) = T::raw_partition(keys, pivot, order) {
        return right;
    }
    if let Some((_, right)) = T::block_partition(keys, pivot, order) {
        return right;
    }
    partition_scalar(keys, pivot, |a, b| T::compare(a, b, order)).1
}

/// Put the rank-`k` element in its final slot. The two sides are partitioned,
/// not necessarily sorted. Panics if `k >= keys.len()`.
pub fn select_nth_unstable_in<T: Key>(
    keys: &mut [T],
    k: usize,
    order: Order,
) -> (&mut [T], &mut T, &mut [T]) {
    assert!(k < keys.len(), "rank exceeds input length");
    if !T::vector_select(keys, k, order) {
        select_impl(
            keys,
            k,
            |a, b| T::compare(a, b, order),
            |xs, p| T::block_partition(xs, p, order),
        );
    }
    let (before, rest) = keys.split_at_mut(k);
    let (nth, after) = rest.split_first_mut().unwrap();
    (before, nth, after)
}

/// Return the first `k` elements sorted in the requested order and the
/// unordered remainder. Ties may be reordered. Panics if `k > keys.len()`.
pub fn partial_sort_unstable_in<T: Key>(
    keys: &mut [T],
    k: usize,
    order: Order,
) -> (&mut [T], &mut [T]) {
    if k != 0 && k < keys.len() {
        select_nth_unstable_in(keys, k, order);
    }
    let (prefix, rest) = keys.split_at_mut(k);
    sort_unstable_in(prefix, order);
    (prefix, rest)
}

pub(super) const INSERTION_MAX: usize = 16;

pub(super) fn insertion<T: Copy>(xs: &mut [T], cmp: impl Fn(T, T) -> Ordering) {
    for i in 1..xs.len() {
        let value = xs[i];
        let mut j = i;
        while j != 0 && cmp(value, xs[j - 1]) == Less {
            xs[j] = xs[j - 1];
            j -= 1;
        }
        xs[j] = value;
    }
}

fn partition<T: Copy>(
    xs: &mut [T],
    cmp: impl Fn(T, T) -> Ordering,
    fast: &impl Fn(&mut [T], T) -> Option<(usize, usize)>,
) -> (usize, usize) {
    let (mut a, mut b, mut c) = (xs[0], xs[xs.len() / 2], xs[xs.len() - 1]);
    if cmp(a, b) == Greater {
        core::mem::swap(&mut a, &mut b);
    }
    if cmp(b, c) == Greater {
        core::mem::swap(&mut b, &mut c);
    }
    if cmp(a, b) == Greater {
        b = a;
    }
    let pivot = b;
    if let Some(r) = fast(xs, pivot) {
        return r;
    }
    partition_scalar(xs, pivot, cmp)
}

fn partition_scalar<T: Copy>(
    xs: &mut [T],
    pivot: T,
    cmp: impl Fn(T, T) -> Ordering,
) -> (usize, usize) {
    let (mut lo, mut i, mut hi) = (0, 0, xs.len());
    // [0,lo) < pivot, [lo,i) == pivot, [hi,n) > pivot.
    while i < hi {
        match cmp(xs[i], pivot) {
            Less => {
                xs.swap(lo, i);
                lo += 1;
                i += 1;
            }
            Equal => i += 1,
            Greater => {
                hi -= 1;
                xs.swap(i, hi);
            }
        }
    }
    (lo, hi)
}

pub(super) fn sort_impl<T: Copy>(
    xs: &mut [T],
    cmp: impl Fn(T, T) -> Ordering,
    small: impl Fn(&mut [T]) -> bool,
    fast: impl Fn(&mut [T], T) -> Option<(usize, usize)>,
) {
    sort_loop(xs, heap::RECURSION_BUDGET, &cmp, &small, &fast);
}

fn sort_loop<T: Copy>(
    mut xs: &mut [T],
    mut budget: u32,
    cmp: &impl Fn(T, T) -> Ordering,
    small: &impl Fn(&mut [T]) -> bool,
    fast: &impl Fn(&mut [T], T) -> Option<(usize, usize)>,
) {
    while xs.len() > INSERTION_MAX {
        if budget == 0 {
            heap::sort_by(xs, |a, b| cmp(*a, *b));
            return;
        }
        budget -= 1;
        let (lo, hi) = partition(xs, cmp, fast);
        let (left, rest) = xs.split_at_mut(lo);
        let right = &mut rest[hi - lo..];
        let (small_side, large_side) = if left.len() < right.len() {
            (left, right)
        } else {
            (right, left)
        };
        sort_loop(small_side, budget, cmp, small, fast);
        xs = large_side;
    }
    if !small(xs) {
        insertion(xs, cmp);
    }
}

pub(super) fn select_impl<T: Copy>(
    mut xs: &mut [T],
    mut k: usize,
    cmp: impl Fn(T, T) -> Ordering,
    fast: impl Fn(&mut [T], T) -> Option<(usize, usize)>,
) -> T {
    let mut budget = heap::RECURSION_BUDGET;
    while xs.len() > INSERTION_MAX {
        if budget == 0 {
            heap::select_by(xs, k, |a, b| cmp(*a, *b));
            return xs[k];
        }
        budget -= 1;
        let (lo, hi) = partition(xs, &cmp, &fast);
        if k < lo {
            xs = &mut xs[..lo];
        } else if k >= hi {
            xs = &mut xs[hi..];
            k -= hi;
        } else {
            return xs[k];
        }
    }
    insertion(xs, cmp);
    xs[k]
}

/// Try the narrower VQSort when every high dword is implied by the first
/// block. Keep the original order on a mismatch so the full-width sort can run.
pub(super) fn sort_shared_prefix_words<S: Simd>(
    s: S,
    words: &mut [u32],
    prefix: fearless_simd::u32x8<S>,
    bias: fearless_simd::u32x8<S>,
    sort: impl FnOnce(&mut [u32]) -> bool,
) -> bool {
    let len = words.len() / 2;
    use fearless_simd::u32x8;
    let packed = s.vectorize(
        #[inline(always)]
        || {
            let mut end = 0;
            // Test two groups with one mask reduction, loading both
            // sources before writing their compacted ranks.
            while len - end >= 16 {
                let block = &words[2 * end..2 * end + 32];
                let load = |i| u32x8::from_slice(s, &block[i..i + 8]);
                let (lo0, hi0) = s.deinterleave_u32x8(load(0), load(8));
                let (lo1, hi1) = s.deinterleave_u32x8(load(16), load(24));
                if (hi0.simd_ne(prefix) | hi1.simd_ne(prefix)).any_true() {
                    return end;
                }
                let ranks = &mut words[end..end + 16];
                (lo0 ^ bias).store_slice(&mut ranks[..8]);
                (lo1 ^ bias).store_slice(&mut ranks[8..]);
                end += 16;
            }
            while end < len {
                // The final vector can overlap its predecessor. Its input
                // is always beyond the already compacted prefix.
                let i = end.min(len - 8);
                let block = &words[2 * i..2 * i + 16];
                let a = u32x8::from_slice(s, &block[..8]);
                let b = u32x8::from_slice(s, &block[8..]);
                let (rank, high) = s.deinterleave_u32x8(a, b);
                if high.simd_ne(prefix).to_bitmask() != 0 {
                    break;
                }
                (rank ^ bias).store_slice(&mut words[i..i + 8]);
                end = i + 8;
            }
            end
        },
    );
    if packed == 0 {
        return false;
    }
    let sorted = packed == len && sort(&mut words[..len]);

    // Expand backwards, including on a late mismatch: only the prefix
    // was modified and its rank order is still the original one then.
    s.vectorize(
        #[inline(always)]
        || {
            let expand = |dst: &mut [u32], rank: u32x8<_>| {
                let (a, b) = s.interleave_u32x8(rank ^ bias, prefix);
                a.store_slice(&mut dst[..8]);
                b.store_slice(&mut dst[8..16]);
            };
            // Save the overlapping first vector before writing its tail.
            let head = u32x8::from_slice(s, &words[..8]);
            let mut end = packed;
            while end > 8 {
                end -= 8;
                let rank = u32x8::from_slice(s, &words[end..end + 8]);
                expand(&mut words[2 * end..], rank);
            }
            expand(words, head);
        },
    );
    sorted
}
