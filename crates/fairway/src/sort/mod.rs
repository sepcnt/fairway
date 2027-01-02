//! Ordering contracts shared by direct and indirect sorting.
//! Floating NaNs sort last in both directions; signed zeros are equivalent.
//! Unlike some Highway paths, a direct Fairway sort keeps all original NaN
//! payloads as part of the permutation. Stable index sorts break ties by index.
//! SIMD is selected using runtime CPU capabilities; scalar fallbacks preserve the same order.

mod cached;
#[doc(hidden)]
pub mod internal;
mod ips4o;
mod key;
pub(crate) mod order;
mod sorting_networks;
mod traits;
mod traits128;
mod vqargsort;
mod vqsort;
pub use cached::CachedKey;
pub(crate) use cached::sort_by_cached_key;
#[cfg(feature = "half")]
pub use half::f16;
pub use ips4o::Sorter as Ips4o;
pub use key::{IndexKey, IndexOp, K32V32, K64V64, Key};
pub use order::{Order, Ties};
pub(crate) use vqargsort::sorted_indices;
pub use vqargsort::{
    arg_partial_sort, arg_select, arg_sort, arg_sort_with_scratch, order_indices_with_scratch,
    sorted_indices_in,
};
pub use vqsort::{
    partial_sort_unstable_in, partition_by_pivot, select_nth_unstable_in, sort_unstable_in,
};

/// Stably order a slice, preserving the input order of ties.
/// See [`SimdSlice::simd_sort`](crate::SimdSlice::simd_sort) for ascending order.
#[inline]
pub fn sort_in<T: Key>(keys: &mut [T], order: Order) {
    T::stable_sort(keys, order);
}
