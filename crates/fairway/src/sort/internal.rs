//! Kernel entry points used by the Highway comparison harness.
pub use super::vqargsort::wide::{finish_f64_index_scratch, prepare_f64_index_scratch};
use super::{Key, Order, vqsort::insertion};

/// Apply the small-array kernel without the outer sorting algorithm.
#[doc(hidden)]
pub fn sort_base_case<T: Key>(keys: &mut [T], order: Order) {
    if !T::small_sort(keys, order) {
        insertion(keys, |a, b| T::compare(a, b, order));
    }
}
