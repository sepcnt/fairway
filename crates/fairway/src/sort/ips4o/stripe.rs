#![forbid(unsafe_code)]
//! Staged IPS4o phase: classify a stripe; keep full blocks in the input
//! prefix and the remaining values in bounded per-bucket buffers.

use core::cmp::Ordering;
use std::alloc::Allocator;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fairway_simd::{Native, QwordTable, WordTable};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use fearless_simd::prelude::*;

use crate::sort::{K64V64, Key, Order};

pub struct Classifier<T, A: Allocator> {
    tree: Vec<T, A>,
    splitters: Vec<T, A>,
    levels: u32,
    order: Order,
}

impl<T: Copy, A: Allocator + Clone> Classifier<T, A> {
    /// The caller supplies a sorted, nonempty set of 2^levels - 1 splitters.
    /// The sample planner chooses the levels and deduplicates as needed.
    pub fn from_splitters(splitters: Vec<T, A>, order: Order) -> Self {
        let leaves = splitters.len() + 1;
        assert!(leaves > 1 && leaves.is_power_of_two());
        let mut tree = crate::filled_in(splitters[0], leaves, splitters.allocator().clone());
        fn lay_out<T: Copy>(tree: &mut [T], at: usize, sorted: &[T]) {
            if let Some((lo, pivot, hi)) = middle(sorted) {
                tree[at] = *pivot;
                lay_out(tree, at * 2, lo);
                lay_out(tree, at * 2 + 1, hi);
            }
        }
        fn middle<T>(sorted: &[T]) -> Option<(&[T], &T, &[T])> {
            let (lo, mid_and_hi) = sorted.split_at(sorted.len() / 2);
            let (mid, hi) = mid_and_hi.split_first()?;
            Some((lo, mid, hi))
        }
        lay_out(&mut tree, 1, &splitters);
        Self {
            tree,
            splitters,
            levels: leaves.trailing_zeros(),
            order,
        }
    }

    pub(super) fn alloc(&self) -> A {
        self.tree.allocator().clone()
    }

    pub fn buckets<const EQUAL: bool>(&self) -> usize {
        self.tree.len() << usize::from(EQUAL)
    }

    #[inline]
    pub fn bucket<const EQUAL: bool, F: Fn(T, T) -> Ordering>(&self, key: T, compare: &F) -> usize {
        let mut node = 1;
        for _ in 0..self.levels {
            node = 2 * node + usize::from(compare(self.tree[node], key).is_lt());
        }
        let leaf = node - self.tree.len();
        if EQUAL {
            // The final fallback bucket is not an equality bucket.
            let upper = std::cmp::min(leaf, self.splitters.len() - 1);
            2 * leaf + usize::from(!compare(key, self.splitters[upper]).is_lt())
        } else {
            leaf
        }
    }
}

impl<T: Key, A: Allocator + Clone> Classifier<T, A> {
    pub(super) fn select_rank_window<const EQUAL: bool>(&self) -> Option<RankWindow32> {
        if self.levels < 5 {
            return None;
        }
        let rank = T::RANK32?;
        RankWindow32::new(&self.splitters, |key| rank(key, self.order), EQUAL)
    }

    #[inline(always)]
    pub(super) fn exchange_bucket<const EQUAL: bool, F: Fn(T, T) -> Ordering>(
        &self,
        key: T,
        compare: &F,
        window: Option<&RankWindow32>,
    ) -> usize {
        if let (Some(rank), Some(window)) = (T::RANK32, window) {
            window.bucket(rank(key, self.order))
        } else {
            self.bucket::<EQUAL, F>(key, compare)
        }
    }

    /// An interior ordinary bucket excludes its previous splitter. It
    /// excludes its current splitter too when equality has a separate bucket.
    pub fn singleton_bucket<const OPEN: bool>(&self, index: usize) -> bool {
        index > 0
            && self.splitters.get(index - 1..=index).is_some_and(|bounds| {
                T::singleton_interval::<OPEN>(bounds[0], bounds[1], self.order)
            })
    }
}

pub struct Stripe<T, const BLOCK: usize, A: Allocator> {
    pub flushed: usize,
    pub counts: Vec<usize, A>,
    tails: Vec<T, A>,
    used: Vec<usize, A>,
}

impl<T, const BLOCK: usize, A: Allocator + Clone> Stripe<T, BLOCK, A> {
    pub(super) fn empty(alloc: A) -> Self {
        Self {
            flushed: 0,
            counts: Vec::new_in(alloc.clone()),
            tails: Vec::new_in(alloc.clone()),
            used: Vec::new_in(alloc),
        }
    }

    pub fn tail(&self, bucket: usize) -> &[T] {
        let start = bucket * BLOCK;
        &self.tails[start..start + self.used[bucket]]
    }
}

impl<T: Copy, const BLOCK: usize, A: Allocator + Clone> Stripe<T, BLOCK, A> {
    // Once per stripe, shared across all classifier depths and SIMD targets.
    #[inline(never)]
    fn new(alloc: A, seed: T, buckets: usize) -> Self {
        Self {
            flushed: 0,
            counts: crate::filled_in(0, buckets, alloc.clone()),
            tails: crate::filled_in(seed, buckets * BLOCK, alloc.clone()),
            used: crate::filled_in(0, buckets, alloc),
        }
    }
}

#[inline(never)]
fn count_tails(counts: &mut [usize], used: &[usize]) {
    for (total, &tail) in counts.iter_mut().zip(used) {
        *total += tail;
    }
}

const BATCH: usize = 7;

macro_rules! with_depth {
    ($depth:expr, $run:ident) => {
        match $depth {
            1 => $run!(1),
            2 => $run!(2),
            3 => $run!(3),
            4 => $run!(4),
            5 => $run!(5),
            6 => $run!(6),
            7 => $run!(7),
            8 => $run!(8),
            _ => unreachable!("bounded splitters"),
        }
    };
}

pub fn classify_stripe<
    T: Key + 'static,
    F: Fn(T, T) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    A: Allocator + Clone,
>(
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
) -> Option<Stripe<T, BLOCK, A>> {
    T::classify::<F, BLOCK, EQUAL, _>(xs, classifier, compare)
}

/// Per-key IPS4o dispatch; the default uses scalar classification.
pub trait StripeKey: Sized {
    #[inline]
    fn sort_with(
        sorter: &super::Sorter<impl Allocator + Clone + Send + Sync>,
        keys: &mut [Self],
        order: Order,
    ) where
        Self: Key + Send + Sync + 'static,
    {
        sorter.sort_keys(keys, order);
    }

    /// A monotone rank in the chosen order; equal keys have equal ranks.
    const RANK32: Option<fn(Self, Order) -> u32> = None;

    /// Sort a short key domain directly when counts reconstruct every key.
    fn sort_counted(_keys: &mut [Self], _order: Order) -> bool {
        false
    }

    /// An exact signed rank can replace the entire key for every IPS4o level.
    fn sort_compact(_keys: &mut [Self], _sort: impl FnOnce(&mut [i64]) -> bool) -> bool {
        false
    }

    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>>
    where
        Self: Key + 'static,
    {
        macro_rules! run {
            ($depth:literal) => {
                classify_depth::<Self, F, BLOCK, EQUAL, $depth, _>(xs, classifier, compare)
            };
        }
        with_depth!(classifier.levels, run)
    }
}
impl StripeKey for u8 {
    #[inline]
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        sort_aligned_domain::<_, 256>(keys, order, i64::from, |x| x as u8)
    }
}
impl StripeKey for i8 {
    #[inline]
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        sort_aligned_domain::<_, 256>(
            keys,
            order,
            |x| i64::from(x as u8 ^ 128),
            |x| (x as u8 ^ 128) as i8,
        )
    }
}
impl StripeKey for i16 {}
impl StripeKey for u16 {}
impl StripeKey for u32 {
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        sort_aligned_domain::<_, 256>(keys, order, i64::from, |x| x as u32)
    }
}
impl StripeKey for u64 {
    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>> {
        classify_integer::<_, _, BLOCK, EQUAL, false, _>(xs, classifier, compare)
    }
}
impl StripeKey for u128 {
    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>> {
        // Share the deep scalar walker across levels. Keep the short
        // walks unrolled, where fixed depth pays for itself.
        match classifier.levels {
            1 => classify_depth::<Self, F, BLOCK, EQUAL, 1, _>(xs, classifier, compare),
            2 => classify_depth::<Self, F, BLOCK, EQUAL, 2, _>(xs, classifier, compare),
            3 => classify_depth::<Self, F, BLOCK, EQUAL, 3, _>(xs, classifier, compare),
            _ => classify_depth::<Self, F, BLOCK, EQUAL, 0, _>(xs, classifier, compare),
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn sort_compact(keys: &mut [Self], sort: impl FnOnce(&mut [i64]) -> bool) -> bool {
        crate::sort::traits128::sort_shared_prefix(keys, sort)
    }
}
impl StripeKey for f64 {}
impl StripeKey for crate::sort::K32V32 {}
#[cfg(feature = "half")]
impl StripeKey for half::f16 {
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        let Some(&first) = keys.first() else {
            return false;
        };
        if !first.is_normal() {
            return false;
        }
        // A common sign and exponent leave exactly ten varying mantissa bits.
        sort_aligned_domain::<_, 1024>(
            keys,
            float_bit_order(order, first.is_sign_negative()),
            |key| i64::from(key.to_bits()),
            |bits| Self::from_bits(bits as u16),
        )
    }
}

fn float_bit_order(order: Order, negative: bool) -> Order {
    match (order, negative) {
        (Order::Ascending, false) | (Order::Descending, true) => Order::Ascending,
        (Order::Descending, false) | (Order::Ascending, true) => Order::Descending,
    }
}

impl StripeKey for f32 {
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        let Some(&first) = keys.first() else {
            return false;
        };
        if !first.is_normal() {
            return false;
        }
        // The shared binary prefix proves a common sign and exponent.
        // The low byte holds only mantissa bits, so every reconstructed
        // key is exact, and numeric order reverses for negative keys.
        <i32 as StripeKey>::sort_counted(
            bytemuck::cast_slice_mut(keys),
            float_bit_order(order, first.is_sign_negative()),
        )
    }

    const RANK32: Option<fn(Self, Order) -> u32> = Some(|key, order| match order {
        Order::Ascending => f32_rank::<false>(key),
        Order::Descending => f32_rank::<true>(key),
    });

    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>> {
        let tree = &classifier.tree;
        let sorted = &classifier.splitters;
        crate::sort::order::with_order!(classifier.order, DESC => {
            if classifier.levels >= 5 {
                let gathered = fairytile::select_simd!(
                    s,
                    avx512 => { let _ = s; None },
                    avx2 => classify_word_window_avx2::<BLOCK, _>(s, xs, classifier, EQUAL),
                    portable => { let _ = s; None },
                    scalar => None,
                );
                if let Some(stripe) = gathered {
                    return Some(stripe);
                }
            }
            let sorted: Vec<_, _> = if EQUAL {
                crate::collect_in(sorted.iter().copied().map(f32_rank::<DESC>), classifier.alloc())
            } else {
                Vec::new_in(classifier.alloc())
            };
            let project = f32_rank::<DESC>;
            macro_rules! run {
                ($depth:literal) => {{
                    if EQUAL && $depth <= 2 {
                        let tuned = fairytile::select_simd!(
                            s,
                            avx512 => { let _ = s; None },
                            avx2 => Some(s.vectorize(
                                #[inline(always)]
                                || classify_word_small_equal::<F, BLOCK, $depth, DESC, _>(
                                    s, xs, classifier, compare, &sorted,
                                ),
                            )),
                            portable => { let _ = s; None },
                            scalar => None,
                        );
                        if let Some(stripe) = tuned {
                            return stripe;
                        }
                    }
                    if !EQUAL && $depth >= 5 {
                        let vector = fairytile::select_simd!(
                            s,
                            avx512 => { let _ = s; None },
                            avx2 => {
                                // NaNs sort last in either order. If the highest
                                // splitter is numeric, all pivots are numeric and
                                // the ordered comparison can route unordered keys.
                                if classifier.splitters.last().is_some_and(|key| key.is_nan()) {
                                    None
                                } else {
                                    Some(s.vectorize(
                                        #[inline(always)]
                                        || classify_deep_avx2::<f32, F, BLOCK, $depth, DESC, true, _>(
                                            s, xs, classifier, compare, bytemuck::cast_slice(tree),
                                            |keys| fearless_simd::i32x8::from_slice(s, bytemuck::cast_slice(&keys)),
                                        )
                                    ))
                                }
                            },
                            portable => { let _ = s; None },
                            scalar => None,
                        );
                        if let Some(stripe) = vector { return stripe; }
                    }
                    let tree = crate::collect_in(tree.iter().copied().map(f32_rank::<DESC>), classifier.alloc());
                    classify_word::<F, BLOCK, EQUAL, $depth, { 1 << $depth }, _>(
                        xs, classifier, compare, (&tree, &sorted), project,
                    )
                }};
            }
            with_depth!(classifier.levels, run)
        })
    }
}

impl StripeKey for K64V64 {
    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>> {
        let tree = &classifier.tree;
        let sorted = &classifier.splitters;
        crate::sort::order::with_order!(classifier.order, DESC => {
            let rank = |record: &K64V64| if DESC { !record.key } else { record.key };

            let sorted = if EQUAL {
                crate::collect_in(sorted.iter().map(rank), classifier.alloc())
            } else {
                Vec::new_in(classifier.alloc())
            };
            let project = rank;
            macro_rules! run {
                ($depth:literal) => {{
                    if !EQUAL && $depth >= 5 {
                        let vector = fairytile::select_simd!(
                            s,
                            avx512 => { let _ = s; None },
                            avx2 => {
                                let splits = &classifier.splitters;
                                let lo = rank(&splits[0]);
                                let hi = rank(&splits[splits.len() - 1]);
                                // Ordinary buckets only ask whether a key follows a pivot.
                                // Clamp smaller keys to the first pivot and reserve the last
                                // rank for keys beyond the largest pivot.
                                if hi - lo < u64::from(u32::MAX) {
                                    let word = |k: &K64V64| {
                                        let offset = rank(k).saturating_sub(lo);
                                        offset.min(u64::from(u32::MAX)) as u32 ^ (1 << 31)
                                    };
                                    let pivots = crate::collect_in(tree.iter().map(word), classifier.alloc());
                                    Some(s.vectorize(
                                        #[inline(always)]
                                        || classify_deep_avx2::<K64V64, F, BLOCK, $depth, false, false, _>(
                                            s, xs, classifier, compare, &pivots,
                                            #[inline(always)]
                                            |chunk| fearless_simd::i32x8::from_fn(s, |lane| word(&chunk[lane]) as i32),
                                        ),
                                    ))
                                } else {
                                    let key = |record: &K64V64| (record.key ^ (1u64 << 63)) as i64;
                                    let pivots = crate::collect_in(tree.iter().map(key), classifier.alloc());
                                    Some(s.vectorize(
                                        #[inline(always)]
                                        || classify_simd_depth::<K64V64, F, _, BLOCK, false, 4, $depth, 3, _>(
                                            s, xs, classifier, compare, &pivots, &[],
                                            |chunk| fearless_simd::i64x4::from_fn(s, |lane| key(&chunk[lane])),
                                        ),
                                    ))
                                }
                            },
                            portable => { let _ = s; None },
                            scalar => None,
                        );
                        if let Some(stripe) = vector { return stripe; }
                    }
                    let tree = crate::collect_in(tree.iter().map(rank), classifier.alloc());
                    // Share the long scalar walk while retaining the short unrolled paths.
                    classify_late_payload::<K64V64, F, BLOCK, EQUAL, {
                        if $depth <= 3 { $depth } else { 0 }
                    }, _>(xs, classifier, compare, (&tree, &sorted), project)
                }};
            }
            with_depth!(classifier.levels, run)
        })
    }
}

impl StripeKey for i64 {
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        sort_aligned_domain::<_, 256>(
            keys,
            order,
            core::convert::identity,
            core::convert::identity,
        )
    }

    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let tree = &classifier.tree;
        let vector = fairytile::select_simd!(
            s,
            avx512 => Some(if classifier.levels <= 3 || !EQUAL {
                s.vectorize(
                    #[inline(always)]
                    || classify_simd::<F, _, BLOCK, EQUAL, 8, _>(s, xs, classifier, compare, tree),
                )
            } else {
                classify_integer::<_, _, BLOCK, EQUAL, true, _>(xs, classifier, compare)
            }),
            avx2 => Some(if classifier.levels <= 3 {
                s.vectorize(
                    #[inline(always)]
                    || classify_simd::<F, _, BLOCK, EQUAL, 4, _>(s, xs, classifier, compare, tree),
                )
            } else {
                classify_integer::<_, _, BLOCK, EQUAL, false, _>(xs, classifier, compare)
            }),
            portable => { let _ = s; None },
            scalar => None,
        );
        if let Some(stripe) = vector {
            return stripe;
        }

        classify_integer::<_, _, BLOCK, EQUAL, false, _>(xs, classifier, compare)
    }
}

// Specialize direction and table extent once per stripe. The seven
// independent searches use native signed or unsigned comparisons.
fn classify_integer<
    T: Copy + Ord,
    F: Fn(T, T) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    const PAD: bool,
    A: Allocator + Clone,
>(
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
) -> Option<Stripe<T, BLOCK, A>> {
    crate::sort::order::with_order!(classifier.order, DESC => {
        macro_rules! run {
            ($depth:literal) => {
                classify_projected::<T, T, F, BLOCK, EQUAL, $depth, { 1 << $depth }, PAD, _>(
                    xs,
                    classifier,
                    compare,
                    (&classifier.tree, &classifier.splitters),
                    core::convert::identity,
                    |a, b| if DESC { a > b } else { a < b },
                )
            };
        }
        with_depth!(classifier.levels, run)
    })
}

fn sort_aligned_domain<T: Copy, const BUCKETS: usize>(
    keys: &mut [T],
    order: Order,
    word: impl Fn(T) -> i64,
    key: impl Fn(i64) -> T,
) -> bool {
    let (blocks, tail) = keys.as_chunks::<4>();
    let Some((&first, blocks)) = blocks.split_first() else {
        return false;
    };
    let first = first.map(&word);
    let mask = (BUCKETS - 1) as i64;
    let prefix = first[0] & !mask;
    let fits = |[a, b, c, d]: [i64; 4]| {
        ((a ^ prefix) | (b ^ prefix) | (c ^ prefix) | (d ^ prefix)) & !mask == 0
    };
    if !fits(first) {
        return false;
    }
    // Four independent counters avoid a serial dependency on repeated keys.
    // Do not write the input until the complete prefix has been verified.
    let mut counts = [[0usize; BUCKETS]; 4];
    let bucket = |word: i64| (word & mask) as usize;
    let add = |counts: &mut [[usize; BUCKETS]; 4], [a, b, c, d]: [i64; 4]| {
        counts[0][bucket(a)] += 1;
        counts[1][bucket(b)] += 1;
        counts[2][bucket(c)] += 1;
        counts[3][bucket(d)] += 1;
    };
    add(&mut counts, first);
    for block in blocks {
        let block = block.map(&word);
        if !fits(block) {
            return false;
        }
        add(&mut counts, block);
    }
    for &entry in tail {
        let entry = word(entry);
        if entry & !mask != prefix {
            return false;
        }
        counts[0][bucket(entry)] += 1;
    }
    let mut output = keys;
    for index in 0..BUCKETS {
        let low = if order == Order::Descending {
            BUCKETS - 1 - index
        } else {
            index
        };
        let count = counts[0][low] + counts[1][low] + counts[2][low] + counts[3][low];
        let (same_key, rest) = output.split_at_mut(count);
        same_key.fill(key(prefix | low as i64));
        output = rest;
    }
    true
}

impl StripeKey for i32 {
    fn sort_counted(keys: &mut [Self], order: Order) -> bool {
        sort_aligned_domain::<_, 256>(keys, order, i64::from, |word| word as i32)
    }

    fn classify<
        F: Fn(Self, Self) -> Ordering,
        const BLOCK: usize,
        const EQUAL: bool,
        A: Allocator + Clone,
    >(
        xs: &mut [Self],
        classifier: &Classifier<Self, A>,
        compare: &F,
    ) -> Option<Stripe<Self, BLOCK, A>> {
        crate::sort::order::with_order!(classifier.order, DESC => {
            let order = if DESC { Order::Descending } else { Order::Ascending };
            macro_rules! run {
                ($depth:literal) => {{
                    if EQUAL && $depth <= 2 {
                        let vector = fairytile::select_simd!(
                            s,
                            avx512 => { let _ = s; None },
                            avx2 => Some(s.vectorize(
                                #[inline(always)]
                                || classify_i32_rank_equal::<F, BLOCK, $depth, DESC, _>(
                                    s, xs, classifier, compare,
                                ),
                            )),
                            portable => { let _ = s; None },
                            scalar => None,
                        );
                        if let Some(stripe) = vector { return stripe; }
                    }
                    if !EQUAL && $depth >= 5 {
                        let vector = fairytile::select_simd!(
                            s,
                            avx512 => {
                                Some(s.vectorize(
                                    #[inline(always)]
                                    || classify_deep_i32_avx512::<F, BLOCK, $depth, DESC, _>(
                                        s, xs, classifier, compare,
                                    )
                                ))
                            },
                            avx2 => {
                                let pivots = &classifier.tree;
                                Some(s.vectorize(
                                    #[inline(always)]
                                    || classify_deep_avx2::<i32, F, BLOCK, $depth, DESC, false, _>(
                                        s, xs, classifier, compare, bytemuck::cast_slice(pivots),
                                        |keys| {
                                            fearless_simd::i32x8::from_slice(s, &keys)
                                        },
                                    )
                                ))
                            },
                            portable => { let _ = s; None },
                            scalar => None,
                        );
                        if let Some(stripe) = vector { return stripe; }
                    }
                    if EQUAL && $depth > 3 {
                        return classify_deep_i32_scalar::<F, BLOCK, DESC, _>(
                            xs, classifier, compare,
                        );
                    }
                    classify_projected::<i32, i32, F, BLOCK, EQUAL, $depth, { 1 << $depth }, true, _>(
                        xs, classifier, compare, (&classifier.tree, &classifier.splitters),
                        core::convert::identity, |a, b| i32::compare(a, b, order).is_lt(),
                    )
                }};
            }
            with_depth!(classifier.levels, run)
        })
    }
}

// Share only the deep duplicate-key fallback. Keep ordinary buckets
// and both SIMD paths specialized at their literal depths.
#[inline(never)]
fn classify_deep_i32_scalar<
    F: Fn(i32, i32) -> Ordering,
    const BLOCK: usize,
    const DESC: bool,
    A: Allocator + Clone,
>(
    xs: &mut [i32],
    classifier: &Classifier<i32, A>,
    compare: &F,
) -> Option<Stripe<i32, BLOCK, A>> {
    let order = if DESC {
        Order::Descending
    } else {
        Order::Ascending
    };
    // The dynamic loop selects the last upper bound directly rather than
    // constructing a depth-specific array with that bound duplicated.
    classify_projected::<i32, i32, F, BLOCK, true, 0, 0, false, _>(
        xs,
        classifier,
        compare,
        (&classifier.tree, &classifier.splitters),
        core::convert::identity,
        |a, b| i32::compare(a, b, order).is_lt(),
    )
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_i32_rank_equal<
    F: Fn(i32, i32) -> Ordering,
    const BLOCK: usize,
    const DEPTH: usize,
    const DESC: bool,
    A: Allocator + Clone,
>(
    s: fearless_simd::Avx2,
    xs: &mut [i32],
    classifier: &Classifier<i32, A>,
    compare: &F,
) -> Option<Stripe<i32, BLOCK, A>> {
    use fearless_simd::i32x8;

    let seed = *xs.first()?;
    let buckets = classifier.buckets::<true>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let sorted = &classifier.splitters;
    let first = i32x8::splat(s, sorted[0]);
    let rest = (DEPTH == 2).then(|| (i32x8::splat(s, sorted[1]), i32x8::splat(s, sorted[2])));
    let zero = i32x8::splat(s, 0);
    let one = i32x8::splat(s, 1);
    let last = i32x8::splat(s, (1 << DEPTH) - 1);
    let before = |pivot: i32x8<_>, key: i32x8<_>| {
        (if DESC {
            key.simd_lt(pivot)
        } else {
            pivot.simd_lt(key)
        })
        .select(one, zero)
    };
    let mut read = 0;
    while let Some(&keys) = xs[read..].first_chunk::<8>() {
        let values = i32x8::from_slice(s, &keys);
        let mut rank = before(first, values);
        let mut equal = values.simd_eq(first);
        if let Some((second, third)) = rest {
            rank += before(second, values) + before(third, values);
            equal |= values.simd_eq(second) | values.simd_eq(third);
        }
        let ids = (rank << 1) | (equal | rank.simd_eq(last)).select(one, zero);
        for (key, &id) in keys.into_iter().zip(ids.as_slice()) {
            flush_or_push(xs, &mut phase, key, id as usize);
        }
        read += 8;
    }
    while let Some(&key) = xs.get(read) {
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<true, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_deep_avx2<
    T: Copy + 'static,
    F: Fn(T, T) -> Ordering,
    const BLOCK: usize,
    const DEPTH: usize,
    const DESC: bool,
    const FLOAT: bool,
    A: Allocator + Clone,
>(
    s: fearless_simd::Avx2,
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
    pivots: &[u32],
    packet: impl Fn([T; 8]) -> fearless_simd::i32x8<fearless_simd::Avx2>,
) -> Option<Stripe<T, BLOCK, A>> {
    use fearless_simd::{f32x8, i32x8, u32x8};
    let seed = *xs.first()?;
    let buckets = classifier.buckets::<false>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let root = i32x8::splat(s, pivots[1] as i32);
    let registers: [u32x8<_>; 3] = std::array::from_fn(|i| {
        let width = 2 << i;
        u32x8::from_fn(s, |lane| pivots[width + (lane & (width - 1))])
    });
    let layer_five = (DEPTH > 4).then(|| {
        [
            u32x8::from_slice(s, &pivots[16..24]),
            u32x8::from_slice(s, &pivots[24..32]),
        ]
    });
    let layer_six = (DEPTH > 5).then(|| {
        core::array::from_fn::<_, 4, _>(|bank| {
            let start = 32 + 8 * bank;
            u32x8::from_slice(s, &pivots[start..start + 8])
        })
    });
    let table = WordTable::new(pivots).expect("splitter tree extent");
    let base = u32x8::splat(s, 1 << DEPTH);
    let one = u32x8::splat(s, 1);
    let zero = u32x8::splat(s, 0);
    let right = |pivot: i32x8<_>, key: i32x8<_>| {
        let follows = if FLOAT {
            let key = key.bitcast::<f32x8<_>>();
            let pivot = pivot.bitcast::<f32x8<_>>();
            // A NaN key follows every numeric pivot. Ordered comparisons
            // also keep both representations of zero on the same route.
            !(if DESC {
                key.simd_ge(pivot)
            } else {
                key.simd_le(pivot)
            })
        } else if DESC {
            key.simd_lt(pivot)
        } else {
            pivot.simd_lt(key)
        };
        follows.select(one, zero)
    };
    let mut read = 0;
    while let Some(&keys) = xs[read..].as_chunks::<8>().0.first_chunk::<2>() {
        // Keep projection and the first comparison within the AVX2 kernel.
        let vecs = [packet(keys[0]), packet(keys[1])];
        let mut nodes = [
            (one << 1) | right(root, vecs[0]),
            (one << 1) | right(root, vecs[1]),
        ];
        for row in registers {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                let pivot = s.permute_words(row, *node).bitcast::<i32x8<_>>();
                *node = (*node << 1) | right(pivot, key);
            }
        }
        if let Some([lower, upper]) = layer_five {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                // Heap indices on this level are 16..32. The permutation
                // uses the low three bits, and bit 3 selects the bank.
                let high = node.bitcast::<i32x8<_>>().simd_gt(i32x8::splat(s, 23));
                let pivot = high.select(
                    s.permute_words(upper, *node).bitcast::<i32x8<_>>(),
                    s.permute_words(lower, *node).bitcast::<i32x8<_>>(),
                );
                *node = (*node << 1) | right(pivot, key);
            }
        }
        if let Some(banks) = layer_six {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                // Heap indices 32..64 use low bits 0..2 for lane lookup,
                // bit 3 for the bank within the half and bit 4 for the half.
                let select_bank = (*node & u32x8::splat(s, 8)).simd_ne(zero);
                let select_half = node.bitcast::<i32x8<_>>().simd_gt(i32x8::splat(s, 47));
                let [a, b, c, d] = banks.map(|bank| s.permute_words(bank, *node));
                let low = select_bank.select(b, a);
                let high = select_bank.select(d, c);
                let pivot =
                    select_half.select(high.bitcast::<i32x8<_>>(), low.bitcast::<i32x8<_>>());
                *node = (*node << 1) | right(pivot, key);
            }
        }
        for _ in 6..DEPTH {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                let pivot = s.gather_word_table(table, *node).bitcast::<i32x8<_>>();
                *node = (*node << 1) | right(pivot, key);
            }
        }
        for (node, packet) in nodes.into_iter().zip(keys) {
            let ids = node - base;
            for (key, &id) in packet.into_iter().zip(ids.as_slice()) {
                flush_or_push(xs, &mut phase, key, id as usize);
            }
        }
        read += 16;
    }
    while read < xs.len() {
        let key = xs[read];
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<false, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_deep_i32_avx512<
    F: Fn(i32, i32) -> Ordering,
    const BLOCK: usize,
    const DEPTH: usize,
    const DESC: bool,
    A: Allocator + Clone,
>(
    s: fearless_simd::Avx512,
    xs: &mut [i32],
    classifier: &Classifier<i32, A>,
    compare: &F,
) -> Option<Stripe<i32, BLOCK, A>> {
    use fearless_simd::{i32x16, u32x16};
    let pivots = bytemuck::cast_slice(&classifier.tree);
    let seed = *xs.first()?;
    let buckets = classifier.buckets::<false>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let root = i32x16::splat(s, pivots[1] as i32);
    let registers: [u32x16<_>; 4] = std::array::from_fn(|i| {
        let width = 2 << i;
        u32x16::from_fn(s, |lane| pivots[width + (lane & (width - 1))])
    });
    let layer_six = (DEPTH > 5).then(|| {
        [
            u32x16::from_slice(s, &pivots[32..48]),
            u32x16::from_slice(s, &pivots[48..64]),
        ]
    });
    let table = WordTable::new(pivots).expect("splitter tree extent");
    let base = u32x16::splat(s, 1 << DEPTH);
    let one = u32x16::splat(s, 1);
    let zero = u32x16::splat(s, 0);
    let right = |pivot: i32x16<_>, key: i32x16<_>| {
        (if DESC {
            key.simd_lt(pivot)
        } else {
            pivot.simd_lt(key)
        })
        .select(one, zero)
    };
    let mut read = 0;
    while let Some(&keys) = xs[read..].as_chunks::<16>().0.first_chunk::<2>() {
        // Keep both packets and root decisions in the AVX512 frame instead
        // of moving ZMM packets through an out-of-line array::map call.
        let vecs = [
            i32x16::from_slice(s, &keys[0]),
            i32x16::from_slice(s, &keys[1]),
        ];
        let mut nodes = [
            (one << 1) | right(root, vecs[0]),
            (one << 1) | right(root, vecs[1]),
        ];
        for row in registers {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                let pivot = s.permute_words(row, *node).bitcast::<i32x16<_>>();
                *node = (*node << 1) | right(pivot, key);
            }
        }
        if let Some([lower, upper]) = layer_six {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                // Heap nodes 32..64: low four bits index a bank.
                let high = (*node & u32x16::splat(s, 16)).simd_ne(zero);
                let pivot = high
                    .select(s.permute_words(upper, *node), s.permute_words(lower, *node))
                    .bitcast::<i32x16<_>>();
                *node = (*node << 1) | right(pivot, key);
            }
        }
        for _ in 6..DEPTH {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                let pivot = s.gather_word_table(table, *node).bitcast::<i32x16<_>>();
                *node = (*node << 1) | right(pivot, key);
            }
        }
        for (node, packet) in nodes.into_iter().zip(keys) {
            let ids = node - base;
            for (key, &id) in packet.into_iter().zip(ids.as_slice()) {
                flush_or_push(xs, &mut phase, key, id as usize);
            }
        }
        read += 32;
    }
    while read < xs.len() {
        let key = xs[read];
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<false, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_simd<
    F: Fn(i64, i64) -> Ordering,
    S: Native,
    const BLOCK: usize,
    const EQUAL: bool,
    const LANES: usize,
    A: Allocator + Clone,
>(
    s: S,
    xs: &mut [i64],
    classifier: &Classifier<i64, A>,
    compare: &F,
    tree: &[i64],
) -> Option<Stripe<i64, BLOCK, A>> {
    let load = |chunk: &[i64; LANES]| S::i64s::from_slice(s, chunk);
    macro_rules! run {
        ($depth:literal) => {
            if EQUAL && LANES == 4 && $depth <= 2 {
                classify_simd_depth::<i64, F, S, BLOCK, EQUAL, LANES, $depth, 1, _>(
                    s,
                    xs,
                    classifier,
                    compare,
                    tree,
                    &classifier.splitters,
                    load,
                )
            } else {
                classify_simd_depth::<i64, F, S, BLOCK, EQUAL, LANES, $depth, 3, _>(
                    s,
                    xs,
                    classifier,
                    compare,
                    tree,
                    &classifier.splitters,
                    load,
                )
            }
        };
    }
    with_depth!(classifier.levels, run)
}

/// Feed the original scatter in input order; only splitter search is SIMD.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_simd_depth<
    T: Copy + 'static,
    F: Fn(T, T) -> Ordering,
    S: Native,
    const BLOCK: usize,
    const EQUAL: bool,
    const LANES: usize,
    const DEPTH: u32,
    const GROUPS: usize,
    A: Allocator + Clone,
>(
    s: S,
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
    tree: &[i64],
    sorted: &[i64],
    project: impl Fn(&[T; LANES]) -> S::i64s,
) -> Option<Stripe<T, BLOCK, A>> {
    let seed = *xs.first()?;
    let buckets = classifier.buckets::<EQUAL>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let root = S::i64s::splat(s, tree[1]);
    let children = (DEPTH >= 2).then(|| (S::i64s::splat(s, tree[2]), S::i64s::splat(s, tree[3])));
    let level3 = (DEPTH >= 3).then(|| S::i64s::from_fn(s, |lane| tree[4 + lane % 4]));
    let level4 = (LANES == 8 && DEPTH >= 4).then(|| S::i64s::from_slice(s, &tree[8..16]));
    let memory_start = if LANES == 8 { 4 } else { 3 };
    let tree = QwordTable::new(tree).expect("splitter tree extent");
    let one = S::i64s::splat(s, 1);
    let zero = S::i64s::splat(s, 0);
    let base = S::i64s::splat(s, 1i64 << DEPTH);
    let upper = (EQUAL && LANES == 4 && DEPTH <= 2).then(|| {
        let first = S::i64s::splat(s, sorted[0]);
        let rest =
            (DEPTH == 2).then(|| (S::i64s::splat(s, sorted[1]), S::i64s::splat(s, sorted[2])));
        (first, rest)
    });
    crate::sort::order::with_order!(classifier.order, DESC => {
        let mut read = 0;
        let right = |pivots: S::i64s, keys: S::i64s| {
            if DESC { keys.simd_lt(pivots) } else { pivots.simd_lt(keys) }
        };
        while let Some(batch) = xs[read..].as_chunks::<LANES>().0.first_chunk::<GROUPS>() {
            let vecs = batch.each_ref().map(&project);
            if let Some((first, rest)) = upper {
                for values in vecs {
                    let mut rank = right(first, values).select(one, zero);
                    let mut equal = first.simd_eq(values);
                    if let Some((second, third)) = rest {
                        rank += right(second, values).select(one, zero);
                        rank += right(third, values).select(one, zero);
                        equal |= second.simd_eq(values) | third.simd_eq(values);
                    }
                    // The leaf above the last splitter also has an odd ID.
                    let last = S::i64s::splat(s, (1i64 << DEPTH) - 1);
                    let ids = (rank << 1) | (equal | rank.simd_eq(last)).select(one, zero);
                    for &bucket in ids.as_slice() {
                        let key = xs[read];
                        flush_or_push(xs, &mut phase, key, bucket as usize);
                        read += 1;
                    }
                }
                continue;
            }
            let mut nodes = [one; GROUPS];
            // Root decisions are consumed here, not passed as an array of
            // SIMD masks through array::map's separate feature boundary.
            for (node, values) in nodes.iter_mut().zip(vecs) {
                let root_right = right(root, values);
                *node = (one << 1) | root_right.select(one, zero);
                if let Some((left, right_pivot)) = children {
                    let pivot = root_right.select(right_pivot, left);
                    *node = (*node << 1) | right(pivot, values).select(one, zero);
                }
            }
            // Eytzinger indices start at the width of the level, so wrapped
            // register lookup is relative to that level without subtracting.
            if let Some(pivots) = level3 {
                for (node, v) in nodes.iter_mut().zip(vecs) {
                    let pivot = s.permute_qwords(pivots, *node);
                    *node = (*node << 1) | right(pivot, v).select(one, zero);
                }
            }
            if let Some(pivots) = level4 {
                for (node, v) in nodes.iter_mut().zip(vecs) {
                    let pivot = s.permute_qwords(pivots, *node);
                    *node = (*node << 1) | right(pivot, v).select(one, zero);
                }
            }
            for _ in memory_start..DEPTH {
                for (node, v) in nodes.iter_mut().zip(vecs) {
                    let pivots = s.gather_qword_table(tree, *node);
                    *node = (*node << 1) | right(pivots, v).select(one, zero);
                }
            }
            for nodes in nodes {
                let leaves = nodes - base;
                for &leaf in leaves.as_slice() {
                    let leaf = leaf as usize;
                    let key = xs[read];
                    let bucket = if EQUAL {
                        let upper = leaf.min(classifier.splitters.len() - 1);
                        2 * leaf + usize::from(!compare(key, classifier.splitters[upper]).is_lt())
                    } else {
                        leaf
                    };
                    flush_or_push(xs, &mut phase, key, bucket);
                    read += 1;
                }
            }
        }
        while read < xs.len() {
            let key = xs[read];
            flush_or_push(xs, &mut phase, key, classifier.bucket::<EQUAL, F>(key, compare));
            read += 1;
        }
    });
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

fn classify_word<
    F: Fn(f32, f32) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    const DEPTH: usize,
    const TABLE: usize,
    A: Allocator + Clone,
>(
    xs: &mut [f32],
    classifier: &Classifier<f32, A>,
    compare: &F,
    pivots: (&[u32], &[u32]),
    project: impl Fn(f32) -> u32,
) -> Option<Stripe<f32, BLOCK, A>> {
    let vector = fairytile::select_simd!(
        s,
        avx512 => Some(s.vectorize(
            #[inline(always)]
            || {
                if (1usize << (DEPTH + usize::from(EQUAL))) <= 8 {
                    classify_word_packets::<F, BLOCK, EQUAL, DEPTH, 16, 1, _>(
                        s, xs, classifier, compare, pivots, &project,
                    )
                } else {
                    classify_word_packets::<F, BLOCK, EQUAL, DEPTH, 16, 2, _>(
                        s, xs, classifier, compare, pivots, &project,
                    )
                }
            },
        )),
        avx2 => { let _ = s; None },
        portable => { let _ = s; None },
        scalar => None,
    );
    if let Some(stripe) = vector {
        stripe
    } else if DEPTH > 3 {
        // Share the uncommon deep scalar walk; keep shallow and SIMD
        // classifiers specialized at their literal packet depths.
        classify_deep_word_scalar::<F, BLOCK, EQUAL, _>(xs, classifier, compare, pivots, project)
    } else {
        classify_projected::<f32, u32, F, BLOCK, EQUAL, DEPTH, TABLE, false, _>(
            xs,
            classifier,
            compare,
            pivots,
            project,
            |a, b| a < b,
        )
    }
}

// Keep the shared scalar loop out of the literal depth dispatch.
#[inline(never)]
fn classify_deep_word_scalar<
    F: Fn(f32, f32) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    A: Allocator + Clone,
>(
    xs: &mut [f32],
    classifier: &Classifier<f32, A>,
    compare: &F,
    pivots: (&[u32], &[u32]),
    project: impl Fn(f32) -> u32,
) -> Option<Stripe<f32, BLOCK, A>> {
    classify_projected::<f32, u32, F, BLOCK, EQUAL, 0, 0, false, _>(
        xs,
        classifier,
        compare,
        pivots,
        project,
        |a, b| a < b,
    )
}

// Keep a small splitter range in an L1-sized rank-to-bucket table. The
// two endpoint entries represent all ranks outside the splitter interval.
pub(super) struct RankWindow32 {
    first: u32,
    last: u32,
    ids: [u32; 256],
}

impl RankWindow32 {
    fn new<T: Copy>(splitters: &[T], rank: impl Fn(T) -> u32, equal: bool) -> Option<Self> {
        let first = rank(*splitters.first()?).checked_sub(1)?;
        let last = rank(*splitters.last()?).checked_add(1)?;
        let mut ids = [0; 256];
        let entries = ids.get_mut(..=last.checked_sub(first)? as usize)?;
        let mut pivots = splitters.iter().copied().map(rank).peekable();
        let mut leaf = 0_u32;
        for (offset, entry) in entries.iter_mut().enumerate() {
            let key = first + offset as u32;
            while pivots.next_if(|&pivot| pivot < key).is_some() {
                leaf += 1;
            }
            *entry = if equal {
                2 * leaf + u32::from(pivots.peek().is_none_or(|&pivot| pivot == key))
            } else {
                leaf
            };
        }
        Some(Self { first, last, ids })
    }

    #[inline(always)]
    fn bucket(&self, rank: u32) -> usize {
        let index = rank.clamp(self.first, self.last) - self.first;
        self.ids[index as usize] as usize
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(never)]
fn classify_word_window_avx2<const BLOCK: usize, A: Allocator + Clone>(
    s: fearless_simd::Avx2,
    xs: &mut [f32],
    classifier: &Classifier<f32, A>,
    equal: bool,
) -> Option<Stripe<f32, BLOCK, A>> {
    use fearless_simd::u32x8;

    let splitters = &classifier.splitters;
    let descending = classifier.order == Order::Descending;
    let invert = 0_u32.wrapping_sub(u32::from(descending));
    let rank_key = |key| {
        let rank = f32_rank::<false>(key);
        if rank == u32::MAX {
            rank
        } else {
            rank ^ invert
        }
    };
    let window = RankWindow32::new(splitters, rank_key, equal)?;
    let first = window.first;
    let last = window.last;
    let table = WordTable::new(&window.ids).expect("256-entry rank table");
    let seed = *xs.first()?;
    Some(s.vectorize(
        #[inline(always)]
        || {
            let low = u32x8::splat(s, first);
            let high = u32x8::splat(s, last);
            let mut phase = Stripe::new(
                classifier.alloc(),
                seed,
                classifier.tree.len() << usize::from(equal),
            );
            let mut read = 0;
            while let Some(&keys) = xs[read..].first_chunk::<8>() {
                let ranks = f32_rank_packet_ordered(s, keys, invert);
                let index = s.min_u32x8(s.max_u32x8(ranks, low), high) - low;
                let ids = s.gather_word_table(table, index);
                for (key, &id) in keys.into_iter().zip(ids.as_slice()) {
                    flush_or_push(xs, &mut phase, key, id as usize);
                }
                read += 8;
            }
            while let Some(&key) = xs.get(read) {
                flush_or_push(
                    xs,
                    &mut phase,
                    key,
                    table.word(rank_key(key).clamp(first, last) - first) as usize,
                );
                read += 1;
            }
            count_tails(&mut phase.counts, &phase.used);
            phase
        },
    ))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_word_small_equal<
    F: Fn(f32, f32) -> Ordering,
    const BLOCK: usize,
    const DEPTH: usize,
    const DESC: bool,
    A: Allocator + Clone,
>(
    s: fearless_simd::Avx2,
    xs: &mut [f32],
    classifier: &Classifier<f32, A>,
    compare: &F,
    sorted: &[u32],
) -> Option<Stripe<f32, BLOCK, A>> {
    use fearless_simd::u32x8;

    let seed = *xs.first()?;
    let buckets = classifier.buckets::<true>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let zeros = u32x8::splat(s, 0);
    let ones = u32x8::splat(s, 1);
    let first = u32x8::splat(s, sorted[0]);
    let rest = (DEPTH == 2).then(|| (u32x8::splat(s, sorted[1]), u32x8::splat(s, sorted[2])));
    let last = u32x8::splat(s, (1 << DEPTH) - 1);
    let mut read = 0;
    while let Some(&keys) = xs[read..].first_chunk::<8>() {
        let words = f32_rank_packet::<DESC>(s, keys);
        let mut rank = first.simd_lt(words).select(ones, zeros);
        let mut equal = first.simd_eq(words);
        if let Some((second, third)) = rest {
            rank += second.simd_lt(words).select(ones, zeros);
            rank += third.simd_lt(words).select(ones, zeros);
            equal |= second.simd_eq(words) | third.simd_eq(words);
        }
        let ids = (rank << 1) | (equal | rank.simd_eq(last)).select(ones, zeros);
        for (key, &id) in keys.into_iter().zip(ids.as_slice()) {
            flush_or_push(xs, &mut phase, key, id as usize);
        }
        read += 8;
    }
    while read < xs.len() {
        let key = xs[read];
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<true, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn classify_word_packets<
    F: Fn(f32, f32) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    const DEPTH: usize,
    const LANES: usize,
    const GROUPS: usize,
    A: Allocator + Clone,
>(
    s: fearless_simd::Avx512,
    xs: &mut [f32],
    classifier: &Classifier<f32, A>,
    compare: &F,
    (tree, sorted): (&[u32], &[u32]),
    project: impl Fn(f32) -> u32,
) -> Option<Stripe<f32, BLOCK, A>> {
    let seed = *xs.first()?;
    let buckets = classifier.buckets::<EQUAL>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let register_depth = DEPTH.min(LANES.ilog2() as usize + 1);
    let root = fearless_simd::u32x16::splat(s, tree[1]);
    let registers: [fearless_simd::u32x16<fearless_simd::Avx512>; 4] = std::array::from_fn(|i| {
        let width = 2 << i;
        if i + 1 < register_depth {
            fearless_simd::u32x16::from_fn(s, |lane| tree[width + (lane & (width - 1))])
        } else {
            root
        }
    });
    let table = WordTable::new(tree).expect("splitter tree extent");
    let one = fearless_simd::u32x16::splat(s, 1);
    let zero = fearless_simd::u32x16::splat(s, 0);
    let base = fearless_simd::u32x16::splat(s, 1u32 << DEPTH);
    // Scan one mask per bucket only when a packet has at least twice
    // as many lanes as buckets. This is a tree shape, not a key property.
    let grouped = (1usize << (DEPTH + usize::from(EQUAL))) <= LANES / 2;
    let upper = (grouped && EQUAL)
        .then(|| fearless_simd::u32x16::from_fn(s, |lane| sorted[lane.min(sorted.len() - 1)]));
    let mut read = 0;
    while let Some(batch) = xs[read..].as_chunks::<LANES>().0.first_chunk::<GROUPS>() {
        let keys = *batch;
        let words = keys.map(|k| k.map(&project));
        let vecs = words.map(|w| fearless_simd::u32x16::from_slice(s, &w));
        let mut nodes = vecs.map(|key| (one << 1) | root.simd_lt(key).select(one, zero));
        for &pivots in &registers[..register_depth - 1] {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                let pivot = s.permute_words(pivots, *node);
                *node = (*node << 1) | pivot.simd_lt(key).select(one, zero);
            }
        }
        for _ in register_depth..DEPTH {
            for (node, key) in nodes.iter_mut().zip(vecs) {
                let pivot = s.gather_word_table(table, *node);
                *node = (*node << 1) | pivot.simd_lt(key).select(one, zero);
            }
        }
        for ((nodes, keys), words) in nodes.into_iter().zip(keys).zip(words) {
            let leaves = nodes - base;
            if grouped {
                let ids = if let Some(upper) = upper {
                    let pivots = s.permute_words(upper, leaves);
                    let words = fearless_simd::u32x16::from_slice(s, &words);
                    (leaves << 1) | (!words.simd_lt(pivots)).select(one, zero)
                } else {
                    leaves
                };
                let payload = fearless_simd::u32x16::from_slice(s, bytemuck::cast_slice(&keys));
                for bucket in 0..buckets {
                    let mask = ids.simd_eq(fearless_simd::u32x16::splat(s, bucket as u32));
                    let n = mask.to_bitmask().count_ones() as usize;
                    if n != 0 {
                        let start = bucket * BLOCK;
                        let used = phase.used[bucket];
                        let tails = &mut phase.tails;
                        let available = &mut tails[start + used..start + BLOCK];
                        if let Some((written, _)) = fairway_simd::x86::compress_store_u32x16(
                            s,
                            payload,
                            mask,
                            bytemuck::cast_slice_mut::<f32, u32>(available),
                        ) {
                            phase.used[bucket] += written;
                            continue;
                        }
                        // The block boundary still uses the existing scalar flush.
                        let packed = payload.compress(mask);
                        let mut records = [0.0_f32; LANES];
                        records.copy_from_slice(bytemuck::cast_slice(packed.as_slice()));
                        append_group(xs, &mut phase, &records[..n], bucket);
                    }
                }
                continue;
            }
            for (lane, (key, word)) in keys.into_iter().zip(words).enumerate() {
                let leaf = leaves[lane] as usize;
                let bucket = if EQUAL {
                    let upper = leaf.min(sorted.len() - 1);
                    2 * leaf + usize::from(word >= sorted[upper])
                } else {
                    leaf
                };
                flush_or_push(xs, &mut phase, key, bucket);
            }
        }
        read += LANES * GROUPS;
    }
    while read < xs.len() {
        let key = xs[read];
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<EQUAL, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

/// Rank words for numeric comparison, with signed zeros equal and all
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn f32_rank_packet<const DESC: bool>(
    s: fearless_simd::Avx2,
    keys: [f32; 8],
) -> fearless_simd::u32x8<fearless_simd::Avx2> {
    f32_rank_packet_ordered(s, keys, if DESC { u32::MAX } else { 0 })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn f32_rank_packet_ordered(
    s: fearless_simd::Avx2,
    keys: [f32; 8],
    invert: u32,
) -> fearless_simd::u32x8<fearless_simd::Avx2> {
    use fearless_simd::u32x8;
    let values = &keys;
    let zero = u32x8::splat(s, 0);
    let sign = u32x8::splat(s, 0x8000_0000);
    let max = u32x8::splat(s, u32::MAX);
    let bits = u32x8::from_slice(s, bytemuck::cast_slice(values));
    let bits = bits.simd_eq(sign).select(zero, bits);
    let flip = (bits & sign).simd_eq(zero).select(sign, max);
    let numeric = bits ^ flip;
    let nan = (bits & !sign).simd_gt(u32x8::splat(s, 0x7f80_0000));
    nan.select(max, numeric ^ u32x8::splat(s, invert))
}

/// NaNs ordered last in either direction, as in Key::compare.
#[inline(always)]
fn f32_rank<const DESC: bool>(key: f32) -> u32 {
    let bits = key.to_bits();
    let bits = if bits == 0x8000_0000 { 0 } else { bits };
    let numeric = bits ^ (((bits as i32 >> 31) as u32) | 0x8000_0000);
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        u32::MAX
    } else if DESC {
        !numeric
    } else {
        numeric
    }
}

fn classify_depth<
    T: Copy,
    F: Fn(T, T) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    const DEPTH: usize,
    A: Allocator + Clone,
>(
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
) -> Option<Stripe<T, BLOCK, A>> {
    classify_projected::<T, T, F, BLOCK, EQUAL, DEPTH, 0, false, _>(
        xs,
        classifier,
        compare,
        (&classifier.tree, &classifier.splitters),
        core::convert::identity,
        |a, b| compare(a, b).is_lt(),
    )
}

fn classify_projected<
    T: Copy,
    W: Copy,
    F: Fn(T, T) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    const DEPTH: usize,
    const TABLE: usize,
    const PAD_EQUAL: bool,
    A: Allocator + Clone,
>(
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
    (tree, sorted): (&[W], &[W]),
    project: impl Fn(T) -> W,
    before: impl Fn(W, W) -> bool,
) -> Option<Stripe<T, BLOCK, A>> {
    let seed = *xs.first()?;
    let buckets = classifier.buckets::<EQUAL>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    let fixed: Option<&[W; TABLE]> = (TABLE != 0).then(|| tree.try_into().expect("splitter depth"));
    // A physical duplicate of the final splitter, in the same layout
    // as the original IPS4o upper-bound table.
    let uppers = (PAD_EQUAL && EQUAL).then(|| {
        let mut slots = [sorted[TABLE - 2]; TABLE];
        slots[..TABLE - 1].copy_from_slice(sorted);
        slots
    });
    let levels = if DEPTH == 0 {
        classifier.levels as usize
    } else {
        DEPTH
    };
    let mut read = 0;
    while let Some(&keys) = xs[read..].first_chunk::<BATCH>() {
        let words = keys.map(&project);
        let mut nodes = [1; BATCH];
        for _ in 0..levels {
            for (node, &key) in nodes.iter_mut().zip(&words) {
                // A lookup happens before the final leaf is formed, so
                // an internal node is always less than 2^DEPTH.
                let splitter = if let Some(fixed) = fixed {
                    fixed[*node & TABLE.wrapping_sub(1)]
                } else {
                    tree[*node]
                };
                *node = 2 * *node + usize::from(before(splitter, key));
            }
        }
        for ((node, key), word) in nodes.into_iter().zip(keys).zip(words) {
            let leaf = node - tree.len();
            let bucket = if EQUAL {
                let upper = if let Some(uppers) = &uppers {
                    uppers[leaf & TABLE.wrapping_sub(1)]
                } else {
                    sorted[leaf.min(sorted.len() - 1)]
                };
                2 * leaf + usize::from(!before(word, upper))
            } else {
                leaf
            };
            flush_or_push(xs, &mut phase, key, bucket);
        }
        read += BATCH;
    }
    while read < xs.len() {
        let key = xs[read];
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<EQUAL, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

/// Classify only key words. Read each full record immediately before its
/// ordered bucket append, after the tree search no longer needs the packet.
fn classify_late_payload<
    T: Copy,
    F: Fn(T, T) -> Ordering,
    const BLOCK: usize,
    const EQUAL: bool,
    const DEPTH: usize,
    A: Allocator + Clone,
>(
    xs: &mut [T],
    classifier: &Classifier<T, A>,
    compare: &F,
    (tree, sorted): (&[u64], &[u64]),
    project: impl Fn(&T) -> u64,
) -> Option<Stripe<T, BLOCK, A>> {
    let seed = *xs.first()?;
    let buckets = classifier.buckets::<EQUAL>();
    let mut phase = Stripe::new(classifier.alloc(), seed, buckets);
    // The build permits at most 8 splitter levels. Every internal index
    // fits in a byte; at depth 8 the final doubling intentionally wraps
    // to the bucket index. Fixed extent makes any byte index in-bounds.
    let mut internal = [0; 256];
    internal[..tree.len()].copy_from_slice(tree);
    let (levels, base) = if DEPTH == 0 {
        (classifier.levels as usize, tree.len() as u8)
    } else {
        (DEPTH, (1_usize << DEPTH) as u8)
    };
    let mut read = 0;
    while let Some(batch) = xs[read..].first_chunk::<BATCH>() {
        let words: [u64; BATCH] = std::array::from_fn(|lane| project(&batch[lane]));
        let mut nodes = [1_u8; BATCH];
        for _ in 0..levels {
            for (node, &key) in nodes.iter_mut().zip(&words) {
                *node = (*node << 1) | u8::from(internal[usize::from(*node)] < key);
            }
        }
        for (node, word) in nodes.into_iter().zip(words) {
            let leaf = usize::from(node.wrapping_sub(base));
            let bucket = if EQUAL {
                2 * leaf + usize::from(word >= sorted[leaf.min(sorted.len() - 1)])
            } else {
                leaf
            };
            let key = xs[read];
            // A flush uses one full block of earlier input; it never
            // writes the unread suffix beginning at this record.
            flush_or_push(xs, &mut phase, key, bucket);
            read += 1;
        }
    }
    while read < xs.len() {
        let key = xs[read];
        flush_or_push(
            xs,
            &mut phase,
            key,
            classifier.bucket::<EQUAL, F>(key, compare),
        );
        read += 1;
    }
    count_tails(&mut phase.counts, &phase.used);
    Some(phase)
}

// The entire packet was loaded before any group writes to the input.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn append_group<T: Copy, const BLOCK: usize, A: Allocator + Clone>(
    xs: &mut [T],
    phase: &mut Stripe<T, BLOCK, A>,
    mut keys: &[T],
    bucket: usize,
) {
    let start = bucket * BLOCK;
    while let Some((&first, rest)) = keys.split_first() {
        let mut used = phase.used[bucket];
        if used == BLOCK {
            flush_or_push(xs, phase, first, bucket);
            used = 1;
            keys = rest;
        }
        let n = keys.len().min(BLOCK - used);
        let (head, rest) = keys.split_at(n);
        phase.tails[start + used..start + used + n].copy_from_slice(head);
        phase.used[bucket] = used + n;
        keys = rest;
    }
}

#[inline(always)]
fn flush_or_push<T: Copy, const BLOCK: usize, A: Allocator + Clone>(
    xs: &mut [T],
    phase: &mut Stripe<T, BLOCK, A>,
    key: T,
    bucket: usize,
) {
    let used = phase.used[bucket];
    if used == BLOCK {
        flush_and_push(xs, phase, key, bucket);
    } else {
        phase.tails[bucket * BLOCK + used] = key;
        phase.used[bucket] = used + 1;
    }
}

// Share the full-buffer case across classifier depths and SIMD kernels.
// It runs at most once for every BLOCK appends to a bucket.
#[cold]
#[inline(never)]
fn flush_and_push<T: Copy, const BLOCK: usize, A: Allocator + Clone>(
    xs: &mut [T],
    phase: &mut Stripe<T, BLOCK, A>,
    key: T,
    bucket: usize,
) {
    let start = bucket * BLOCK;
    // The full buffer retains earlier inputs already read by this pass.
    let end = phase.flushed + BLOCK;
    xs[phase.flushed..end].copy_from_slice(&phase.tails[start..start + BLOCK]);
    phase.flushed = end;
    phase.counts[bucket] += BLOCK;
    phase.tails[start] = key;
    phase.used[bucket] = 1;
}
