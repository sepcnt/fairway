//! Key contracts and per-type VQSort / VQArgSort instantiations.
#[cfg(target_pointer_width = "64")]
use super::vqargsort::pack_keys;
use super::{
    Order, Ties,
    traits::{lane16, lane32, lane64},
    traits128,
    vqargsort::wide,
};
use core::cmp::Ordering;
#[cfg(feature = "half")]
use half::{f16, prelude::HalfFloatSliceExt};
/// Only the key participates in comparison; the value travels with it.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Eq, PartialEq, zerocopy::FromBytes, zerocopy::IntoBytes)]
pub struct K32V32 {
    pub value: u32,
    pub key: u32,
}

/// Only the key participates in comparison; the value travels with it.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Eq, PartialEq, zerocopy::FromBytes, zerocopy::IntoBytes)]
pub struct K64V64 {
    pub value: u64,
    pub key: u64,
}

mod private {
    use super::Order;

    pub trait Key: Sized + super::super::ips4o::StripeKey {
        fn stable_sort(keys: &mut [Self], order: Order);

        fn singleton_interval<const OPEN: bool>(_: Self, _: Self, _: Order) -> bool {
            false
        }
    }
    pub trait IndexKey: Sized {
        fn counted_order(_keys: &[Self], _indices: &mut [usize], _order: Order) -> bool {
            false
        }
    }
}

/// Types supported by direct sorting and selection.
pub trait Key: Copy + private::Key {
    #[doc(hidden)]
    fn compare(a: Self, b: Self, order: Order) -> Ordering;

    #[doc(hidden)]
    fn block_partition(_keys: &mut [Self], _pivot: Self, _order: Order) -> Option<(usize, usize)> {
        None
    }

    #[doc(hidden)]
    fn raw_partition(_keys: &mut [Self], _pivot: Self, _order: Order) -> Option<usize> {
        None
    }

    #[doc(hidden)]
    fn vector_select(_keys: &mut [Self], _rank: usize, _order: Order) -> bool {
        false
    }

    #[doc(hidden)]
    fn vector_sort(_keys: &mut [Self], _order: Order) -> bool {
        false
    }

    #[doc(hidden)]
    fn small_sort(_keys: &mut [Self], _order: Order) -> bool {
        false
    }
}

/// Index ordering operation for caller-owned scratch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexOp {
    /// Sort the full permutation.
    Sort,
    /// Sort the first k indices.
    Partial(usize),
    /// Partition the permutation and put the selected index at rank k.
    Select(usize),
}

impl IndexOp {
    /// Partition at the first excluded rank before sorting a partial prefix.
    #[inline(always)]
    pub(super) fn apply<T>(self, packed: &mut [T], order: impl Fn(&mut [T], Option<usize>)) {
        match self {
            Self::Sort => order(packed, None),
            Self::Partial(0) => (),
            Self::Partial(k) => {
                if k < packed.len() {
                    order(packed, Some(k));
                }
                order(&mut packed[..k], None);
            }
            Self::Select(k) => order(packed, Some(k)),
        }
    }
}

/// Scalar types supported by index sorting and selection.
pub trait IndexKey: Key + private::IndexKey {
    #[doc(hidden)]
    fn packed_wide_order(
        _keys: &[Self],
        _indices: &mut [usize],
        _scratch: &mut [u128],
        _order: Order,
        _ties: Ties,
        _op: IndexOp,
    ) -> bool {
        false
    }

    #[doc(hidden)]
    fn packed_order(
        _keys: &[Self],
        _indices: &mut [usize],
        _order: Order,
        _ties: Ties,
        _op: IndexOp,
    ) -> bool {
        false
    }
}

macro_rules! consecutive_keys {
    ($($ty:ty),+ $(,)?) => {$(
        impl private::Key for $ty {
            // Equal primitive integers have identical representations.
            #[inline]
            fn stable_sort(keys: &mut [Self], order: Order) {
                super::sort_unstable_in(keys, order);
            }

            #[inline]
            fn singleton_interval<const OPEN: bool>(before: Self, after: Self, order: Order) -> bool {
                if OPEN { return false; }
                match order {
                    Order::Ascending => before.checked_add(1) == Some(after),
                    Order::Descending => before.checked_sub(1) == Some(after),
                }
            }
        }
    )+};
}

consecutive_keys!(u8, i8, i16, u16, i32, u32, i64, u64, u128, isize, usize);

// The native words have the same layout and ordering as the corresponding
// fixed-width integers. Borrow the original allocation for every operation.
macro_rules! native_key {
    ($key:ty, $lane:ty) => {
        impl Key for $key {
            #[inline]
            fn compare(a: Self, b: Self, order: Order) -> Ordering {
                order.apply(a.cmp(&b))
            }

            #[inline]
            fn vector_sort(keys: &mut [Self], order: Order) -> bool {
                <$lane>::vector_sort(bytemuck::cast_slice_mut(keys), order)
            }

            #[inline]
            fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
                <$lane>::vector_select(bytemuck::cast_slice_mut(keys), rank, order)
            }

            #[inline]
            fn small_sort(keys: &mut [Self], order: Order) -> bool {
                <$lane>::small_sort(bytemuck::cast_slice_mut(keys), order)
            }

            #[inline]
            fn raw_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<usize> {
                <$lane>::raw_partition(bytemuck::cast_slice_mut(keys), pivot as $lane, order)
            }

            #[inline]
            fn block_partition(
                keys: &mut [Self],
                pivot: Self,
                order: Order,
            ) -> Option<(usize, usize)> {
                <$lane>::block_partition(bytemuck::cast_slice_mut(keys), pivot as $lane, order)
            }
        }

        impl private::IndexKey for $key {
            #[inline]
            fn counted_order(keys: &[Self], indices: &mut [usize], order: Order) -> bool {
                <$lane as private::IndexKey>::counted_order(
                    bytemuck::cast_slice(keys),
                    indices,
                    order,
                )
            }
        }

        impl IndexKey for $key {
            #[inline]
            fn packed_order(
                keys: &[Self],
                indices: &mut [usize],
                order: Order,
                ties: Ties,
                op: IndexOp,
            ) -> bool {
                <$lane>::packed_order(bytemuck::cast_slice(keys), indices, order, ties, op)
            }
        }

        impl super::ips4o::StripeKey for $key {
            #[inline]
            fn sort_counted(keys: &mut [Self], order: Order) -> bool {
                <$lane>::sort_counted(bytemuck::cast_slice_mut(keys), order)
            }

            #[inline]
            fn sort_with(
                sorter: &super::Ips4o<impl std::alloc::Allocator + Clone + Send + Sync>,
                keys: &mut [Self],
                order: Order,
            ) {
                sorter.sort_unstable_in::<$lane>(bytemuck::cast_slice_mut(keys), order);
            }
        }
    };
}

#[cfg(target_pointer_width = "32")]
native_key!(usize, u32);
#[cfg(target_pointer_width = "32")]
native_key!(isize, i32);
#[cfg(target_pointer_width = "64")]
native_key!(usize, u64);
#[cfg(target_pointer_width = "64")]
native_key!(isize, i64);
// Translate unsigned/signed order in place. Undo the bias even if the
// backend declines the operation: the scalar driver sees the original keys.
pub(super) fn biased<T: Copy + core::ops::BitXorAssign, R>(
    words: &mut [T],
    sign: T,
    run: impl FnOnce(&mut [T]) -> R,
) -> R {
    for word in &mut *words {
        *word ^= sign;
    }
    let result = run(words);
    for word in words {
        *word ^= sign;
    }
    result
}

macro_rules! byte_key {
    ($t:ty, $v:ident, $order:ident) => {
        #[inline]
        fn $order(keys: &mut [$t], order: Order, rank: Option<usize>) -> bool {
            use fearless_simd::{prelude::*, $v};
            use super::vqsort::{partition::{NarrowStore, partition}, recurse_lanes};

            // One column, then one 16 × 16 tile. Beyond that, a full sort
            // just reconstructs the byte alphabet. Selection follows only
            // the partition that contains the requested rank.
            match (keys.len(), rank) {
                (0..=8, _) => super::order::with_order!(order, DESC => {
                    super::sorting_networks::capped::<_, DESC>(keys)
                }),
                (9..=256, _) => fairytile::select_simd!(
                    s,
                    simd => {
                        s.vectorize(#[inline(always)] || {
                            super::order::with_order!(order, DESC => {
                                super::sorting_networks::sort::<_, $v<_>, DESC>(s, keys)
                            })
                        });
                        true
                    },
                    scalar => false,
                ),
                (_, None) => <$t as super::ips4o::StripeKey>::sort_counted(keys, order),
                (_, Some(k)) => fairytile::select_simd!(
                    s,
                    simd => {
                        s.vectorize(#[inline(always)] || {
                            super::order::with_order!(order, DESC => {
                                recurse_lanes::<_, $v<_>, super::traits::GenericBaseCase, 16, 0, DESC>(
                                    s, keys, Some(k),
                                    |xs, pivot| partition::<_, $v<_>, NarrowStore, 64, DESC>(s, xs, pivot),
                                )
                            })
                        });
                        true
                    },
                    scalar => false,
                ),
            }
        }

        impl Key for $t {
            #[inline]
            fn compare(a: Self, b: Self, order: Order) -> Ordering {
                order.apply(a.cmp(&b))
            }
            #[inline]
            fn vector_sort(keys: &mut [Self], order: Order) -> bool {
                $order(keys, order, None)
            }
            #[inline]
            fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
                $order(keys, order, Some(rank))
            }
        }

        impl private::IndexKey for $t {
            fn counted_order(keys: &[Self], indices: &mut [usize], order: Order) -> bool {
                super::vqargsort::counted::by_byte(
                    keys, indices, order, 0, |v| u64::from((v ^ <$t>::MIN) as u8), |_, _| true,
                )
            }
        }
    };
}
byte_key!(u8, u8x16, order_u8);
byte_key!(i8, i8x16, order_i8);

impl Key for i16 {
    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        biased(bytemuck::cast_slice_mut(keys), 1u16 << 15, |words| {
            lane16::sort(words, order, None)
        })
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        biased(bytemuck::cast_slice_mut(keys), 1u16 << 15, |words| {
            lane16::sort(words, order, Some(rank))
        })
    }

    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }
}

impl Key for u16 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        lane16::sort(keys, order, None)
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane16::sort(keys, order, Some(rank))
    }
}

impl Key for u64 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane64::unsigned_order::<true>(keys, order, rank)
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        if sort_shared_high_dword(bytemuck::cast_slice_mut(keys), order) {
            return true;
        }
        lane64::unsigned_order::<false>(keys, order, 0)
    }
}

impl Key for u128 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        traits128::order_key128::<_, false, true>(keys, order, rank)
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        #[cfg(target_endian = "little")]
        if traits128::sort_shared_prefix(keys, |words| lane64::direct_sort(words, order)) {
            return true;
        }
        traits128::order_key128::<_, false, false>(keys, order, 0)
    }

    fn small_sort(keys: &mut [Self], order: Order) -> bool {
        traits128::network_only(keys, order)
    }
}

impl Key for i32 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane32::order_lanes::<false, true>(keys, order, rank)
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        lane32::order_lanes::<false, false>(keys, order, 0)
    }

    fn raw_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<usize> {
        lane32::partition_i32(keys, pivot, order)
    }
}

impl Key for i64 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane64::vector_order::<0, true>(keys, order, rank)
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        if sort_shared_high_dword(bytemuck::cast_slice_mut(keys), order) {
            return true;
        }
        lane64::direct_sort(keys, order)
    }

    fn small_sort(keys: &mut [Self], order: Order) -> bool {
        lane64::network_only(keys, order)
    }

    fn raw_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<usize> {
        lane64::partition::<false>(keys, pivot, order).map(|(_, boundary)| boundary)
    }

    fn block_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<(usize, usize)> {
        lane64::partition::<true>(keys, pivot, order)
    }
}

#[inline]
fn sort_shared_high_dword(words: &mut [u32], order: Order) -> bool {
    use fearless_simd::{prelude::*, u32x8};

    fn sort<S: Simd>(s: S, words: &mut [u32], order: Order) -> bool {
        if S::i64s::LEN > 2 && words.len() < 2 * 1024 {
            return false;
        }
        // Signed and unsigned 64-bit values with the same high dword have
        // identical order in their low dwords. Flip the low sign bit for i32.
        let prefix = u32x8::splat(s, words[1]);
        let bias = u32x8::splat(s, 1 << 31);
        super::vqsort::sort_shared_prefix_words(s, words, prefix, bias, |rank| {
            lane32::order_lanes::<false, false>(bytemuck::cast_slice_mut(rank), order, 0)
        })
    }

    // A 128-bit tier can already benefit beyond the two-lane short cases.
    // Wider tiers amortize compaction only on long inputs.
    if cfg!(target_endian = "big") || words.len() <= 2 * 16 {
        return false;
    }
    fairytile::select_simd!(
        s,
        simd => sort(s, words, order),
        scalar => false,
    )
}

impl Key for u32 {
    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        biased(bytemuck::cast_slice_mut(keys), i32::MIN, |words| {
            lane32::order_lanes::<false, false>(words, order, 0)
        })
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        biased(bytemuck::cast_slice_mut(keys), i32::MIN, |words| {
            lane32::order_lanes::<false, true>(words, order, rank)
        })
    }

    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn raw_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<usize> {
        lane32::partition_u32(keys, pivot, order)
    }
}

impl private::Key for f64 {
    fn stable_sort(keys: &mut [Self], order: Order) {
        stable_float(keys, order, 0.0, f64::is_nan);
    }
}
impl Key for f64 {
    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        lane64::order_f64::<false>(keys, order, 0)
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane64::order_f64::<true>(keys, order, rank)
    }

    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        match a.partial_cmp(&b) {
            Some(c) => order.apply(c),
            None => a.is_nan().cmp(&b.is_nan()),
        }
    }
}

#[cfg(feature = "half")]
impl private::Key for f16 {
    fn stable_sort(keys: &mut [Self], order: Order) {
        stable_float(keys, order, f16::ZERO, f16::is_nan);
    }
}
#[cfg(feature = "half")]
impl Key for f16 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        match a.partial_cmp(&b) {
            Some(c) => order.apply(c),
            None => a.is_nan().cmp(&b.is_nan()),
        }
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        lane16::order_f16(keys.reinterpret_cast_mut(), order, None)
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane16::order_f16(keys.reinterpret_cast_mut(), order, Some(rank))
    }
}

// The only floating-point ties with distinct bit patterns are the zeros
// and NaNs. Save those two runs in input order, not an index per key.
fn stable_float<T: Key + PartialEq>(
    keys: &mut [T],
    order: Order,
    zero: T,
    is_nan: impl Fn(T) -> bool,
) {
    // The ordinary prefix is already compact. Only the suffix starting
    // with the first exceptional key needs to be moved.
    let Some(first) = keys.iter().position(|&x| (x == zero) | is_nan(x)) else {
        return super::sort_unstable_in(keys, order);
    };
    let mut zeros = Vec::new();
    let mut nans = Vec::new();
    let mut n = first;
    for i in first..keys.len() {
        let x = keys[i];
        if x == zero {
            zeros.push(x);
        } else if is_nan(x) {
            nans.push(x);
        } else {
            keys[n] = x;
            n += 1;
        }
    }
    super::sort_unstable_in(&mut keys[..n], order);
    if !zeros.is_empty() {
        let start = keys[..n].partition_point(|&x| T::compare(x, zero, order).is_lt());
        keys.copy_within(start..n, start + zeros.len());
        keys[start..start + zeros.len()].copy_from_slice(&zeros);
    }
    keys[n + zeros.len()..].copy_from_slice(&nans);
}

impl private::Key for f32 {
    fn stable_sort(keys: &mut [Self], order: Order) {
        stable_float(keys, order, 0.0, f32::is_nan);
    }

    #[inline]
    fn singleton_interval<const OPEN: bool>(before: Self, after: Self, order: Order) -> bool {
        let (low, high) = if order == Order::Ascending {
            (before, after)
        } else {
            (after, before)
        };
        if !matches!(low.partial_cmp(&high), Some(Ordering::Less)) {
            return false;
        }
        let next = low.next_up();
        if OPEN {
            next < high && next.next_up() == high
        } else {
            next == high
        }
    }
}
impl Key for f32 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        match a.partial_cmp(&b) {
            Some(c) => order.apply(c),
            None => a.is_nan().cmp(&b.is_nan()),
        }
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        lane32::order_lanes::<true, true>(bytemuck::cast_slice_mut(keys), order, rank)
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        lane32::order_lanes::<true, false>(bytemuck::cast_slice_mut(keys), order, 0)
    }

    fn raw_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<usize> {
        lane32::partition_f32(
            bytemuck::cast_slice_mut(keys),
            pivot.to_bits() as i32,
            order,
        )
    }

    fn small_sort(keys: &mut [Self], order: Order) -> bool {
        lane32::float_base_case(bytemuck::cast_slice_mut(keys), order)
    }
}

// Reserve just enough low bits for the original index. Shared high key
// bits need not take up space in the sortable ranks.
fn stable_pairs<T: Copy, K: Into<u64>>(items: &mut [T], order: Order, key: impl Fn(T) -> K) {
    let Some(&first) = items.first() else { return };
    let base = key(first).into();
    let diff = items
        .iter()
        .fold(0, |bits, &x| bits | (key(x).into() ^ base));
    let width = u64::BITS - diff.leading_zeros();
    if width == 0 {
        return;
    }
    let shift = usize::BITS - (items.len() - 1).leading_zeros();
    let mask = (1usize << shift) - 1;
    let reverse = match order {
        Order::Ascending => 0,
        Order::Descending => u64::MAX,
    };
    fn gather<T: Copy>(items: &mut [T], indices: impl Iterator<Item = usize>) {
        let sorted: Vec<_> = indices.map(|i| items[i]).collect();
        items.copy_from_slice(&sorted);
    }

    // When there are fewer buckets than records the histogram fits
    // in one word per record, and we can scatter directly in linear time.
    if width < shift {
        let buckets = 1usize << width;
        let bucket = |v| (key(v).into() ^ reverse) as usize & (buckets - 1);
        let mut offsets = vec![0; buckets];
        for &v in items.iter() {
            offsets[bucket(v)] += 1;
        }
        let mut pos = 0;
        for count in &mut offsets {
            let n = *count;
            *count = pos;
            pos += n;
        }
        let src = items.to_vec();
        for v in src {
            let pos = &mut offsets[bucket(v)];
            items[*pos] = v;
            *pos += 1;
        }
        return;
    }

    let rank = |(i, v): (usize, &T)| ((key(*v).into() ^ reverse) << shift) | i as u64;
    match width + shift {
        0..=32 => {
            let mut ranks: Vec<_> = items
                .iter()
                .enumerate()
                .map(|x| rank(x) as i32 ^ i32::MIN)
                .collect();
            super::sort_unstable_in(&mut ranks, Order::Ascending);
            gather(
                items,
                ranks
                    .into_iter()
                    .map(|r| (r ^ i32::MIN) as u32 as usize & mask),
            );
        }
        33..=64 => {
            let mut ranks: Vec<_> = items
                .iter()
                .enumerate()
                .map(|x| rank(x) as i64 ^ i64::MIN)
                .collect();
            super::sort_unstable_in(&mut ranks, Order::Ascending);
            gather(items, ranks.into_iter().map(|r| r as usize & mask));
        }
        _ => {
            let keys: Vec<u64> = items.iter().map(|&v| key(v).into()).collect();
            let indices = super::sorted_indices(&keys, order, Ties::OriginalOrder);
            gather(items, indices.into_iter());
        }
    }
}

impl private::Key for K32V32 {
    fn stable_sort(keys: &mut [Self], order: Order) {
        stable_pairs(keys, order, |x| x.key);
    }
}
impl Key for K32V32 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.key.cmp(&b.key))
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        order_pairs::<false>(keys, order, 0)
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        order_pairs::<true>(keys, order, rank)
    }
}

// Keep the payload in the low word and compare the high 32 bits as the rank.
fn order_pairs<const SELECT: bool>(keys: &mut [K32V32], order: Order, rank: usize) -> bool {
    use zerocopy::{FromBytes, IntoBytes};
    let words =
        <[i64]>::mut_from_bytes(keys.as_mut_bytes()).expect("fixed 8-byte key/value layout");
    if cfg!(target_endian = "big") {
        for x in &mut *words {
            *x = x.rotate_left(32);
        }
    }
    let done = biased(words, i64::MIN, |words| {
        lane64::vector_order::<32, SELECT>(words, order, rank)
    });
    if cfg!(target_endian = "big") {
        for x in words {
            *x = x.rotate_left(32);
        }
    }
    done
}

impl private::Key for K64V64 {
    fn stable_sort(keys: &mut [Self], order: Order) {
        stable_pairs(keys, order, |x| x.key);
    }
}
impl Key for K64V64 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.key.cmp(&b.key))
    }

    fn vector_select(keys: &mut [Self], rank: usize, order: Order) -> bool {
        traits128::order_key_value128::<true>(keys, order, rank)
    }

    fn vector_sort(keys: &mut [Self], order: Order) -> bool {
        traits128::order_key_value128::<false>(keys, order, 0)
    }
}

macro_rules! narrow_integer {
    ($ty:ty, $rank:expr) => {
        impl IndexKey for $ty {
            #[cfg(target_pointer_width = "64")]
            fn packed_order(
                keys: &[Self], indices: &mut [usize], order: Order, ties: Ties, op: IndexOp,
            ) -> bool {
                super::order::with_order!(order, DESC => {
                    pack_keys::pack_order(keys, indices, ties, op, |x| {
                        let rank: i32 = ($rank)(x);
                        if DESC { !rank } else { rank }
                    })
                })
            }
        }
    };
}
impl private::IndexKey for u16 {}
impl private::IndexKey for i16 {}
impl private::IndexKey for u32 {}
narrow_integer!(u8, i32::from);
narrow_integer!(i8, i32::from);
narrow_integer!(i16, i32::from);
narrow_integer!(u16, i32::from);
narrow_integer!(u32, |x: u32| x as i32 ^ i32::MIN);

macro_rules! wide_permutation {
    ($rank:expr) => {
        #[cfg(target_pointer_width = "64")]
        fn packed_order(
            keys: &[Self], indices: &mut [usize], order: Order, _ties: Ties, op: IndexOp,
        ) -> bool {
            match op {
                IndexOp::Sort => super::order::with_order!(order, DESC => {
                    pack_keys::wide(keys, indices, |x| ($rank)(x, DESC))
                }),
                IndexOp::Partial(_) | IndexOp::Select(_) => false,
            }
        }
    }
}
impl private::IndexKey for u64 {}
impl IndexKey for u64 {
    wide_permutation!(|x: u64, desc: bool| if desc { !x } else { x });
}
impl private::IndexKey for i64 {}
impl IndexKey for i64 {
    wide_permutation!(|x: i64, desc: bool| {
        let rank = x as u64 ^ (1 << 63);
        if desc { !rank } else { rank }
    });
}
#[cfg(feature = "half")]
impl private::IndexKey for f16 {}
#[cfg(feature = "half")]
impl IndexKey for f16 {}

impl private::IndexKey for f64 {
    fn counted_order(keys: &[Self], indices: &mut [usize], order: Order) -> bool {
        super::vqargsort::counted::f64(keys, indices, order)
    }
}

impl IndexKey for f64 {
    wide_permutation!(|x, desc| if desc {
        wide::rank::<true>(x)
    } else {
        wide::rank::<false>(x)
    });

    fn packed_wide_order(
        keys: &[Self],
        indices: &mut [usize],
        scratch: &mut [u128],
        order: Order,
        ties: Ties,
        op: IndexOp,
    ) -> bool {
        wide::f64_order(keys, indices, scratch, order, ties, op);
        true
    }
}

macro_rules! packed_index_key {
    ($($t:ident),+ $(,)?) => {$(
        impl private::IndexKey for $t {
            fn counted_order(keys: &[Self], indices: &mut [usize], order: Order) -> bool {
                super::vqargsort::counted::$t(keys, indices, order)
            }
        }

        impl IndexKey for $t {
            #[cfg(target_pointer_width = "64")]
            fn packed_order(
                keys: &[Self], indices: &mut [usize], order: Order, ties: Ties, op: IndexOp,
            ) -> bool {
                pack_keys::$t(keys, indices, order, ties, op)
            }
        }
    )+};
}
packed_index_key!(i32, f32);
