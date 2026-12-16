//! Kernel entry points used by the Highway comparison harness.
pub use super::vqargsort::wide::{finish_f64_index_scratch, prepare_f64_index_scratch};
use super::{Key, Order, sorting_networks, vqsort::insertion};
/// Sort up to eight unsigned keys in ascending order.
pub fn sort_u32_leaf(keys: &mut [u32]) {
    assert!(
        sorting_networks::try_sort_u32(keys, Order::Ascending),
        "expected at most eight keys"
    );
}

/// Apply the small-array kernel without the outer sorting algorithm.
#[doc(hidden)]
pub fn sort_base_case<T: Key>(keys: &mut [T], order: Order) {
    if !T::small_sort(keys, order) {
        insertion(keys, |a, b| T::compare(a, b, order));
    }
}
