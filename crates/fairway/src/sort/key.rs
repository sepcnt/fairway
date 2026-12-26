//! Key contracts and per-type VQSort / VQArgSort instantiations.
#[cfg(target_pointer_width = "64")]
use super::vqargsort::pack_keys;
use super::{
    Order, Ties, sorting_networks,
    traits::{lane16, lane32, lane64},
    traits128,
    vqargsort::wide,
    vqsort::partition,
};
use core::cmp::Ordering;
#[cfg(feature = "half")]
use half::{f16, prelude::HalfFloatSliceExt};
/// Only the key participates in comparison; the value travels with it.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

consecutive_keys!(i16, u16, i32, u32, i64, u64, u128);
impl Key for i16 {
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
        lane16::sort(keys, order)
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
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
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
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        order.apply(a.cmp(&b))
    }

    fn block_partition(keys: &mut [Self], pivot: Self, order: Order) -> Option<(usize, usize)> {
        partition::partition_u32(keys, pivot, order)
    }

    fn small_sort(keys: &mut [Self], order: Order) -> bool {
        sorting_networks::try_sort_u32(keys, order)
    }
}

impl private::Key for f64 {}
impl Key for f64 {
    #[inline]
    fn compare(a: Self, b: Self, order: Order) -> Ordering {
        match a.partial_cmp(&b) {
            Some(c) => order.apply(c),
            None => a.is_nan().cmp(&b.is_nan()),
        }
    }
}

#[cfg(feature = "half")]
impl private::Key for f16 {}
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

impl private::Key for f32 {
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

macro_rules! records {
    ($($t:ty),* $(,)?) => {$(
        impl private::Key for $t {}
        impl Key for $t {
            #[inline]
            fn compare(a: Self, b: Self, order: Order) -> Ordering {
                order.apply(a.key.cmp(&b.key))
            }
        }
    )*};
}
records!(K32V32);

impl private::Key for K64V64 {}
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

macro_rules! index_keys {
    ($($t:ty),* $(,)?) => {$(
        impl private::IndexKey for $t {}
        impl IndexKey for $t {}
    )*};
}
index_keys!(i16, u16, u32, i64, u64);
#[cfg(feature = "half")]
index_keys!(f16);

impl private::IndexKey for f64 {
    fn counted_order(keys: &[Self], indices: &mut [usize], order: Order) -> bool {
        super::vqargsort::counted::f64(keys, indices, order)
    }
}

impl IndexKey for f64 {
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
