//! Ordering contracts shared by direct and indirect sorting.
//! Floating NaNs sort last in both directions; signed zeros are equivalent.
//! Unlike some Highway paths, a direct Fairway sort keeps all original NaN
//! payloads as part of the permutation. Stable index sorts break ties by index.
//! SIMD is selected using runtime CPU capabilities; scalar fallbacks preserve the same order.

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
#[cfg(feature = "half")]
pub use half::f16;
pub use ips4o::Sorter as Ips4o;
pub use key::{IndexKey, IndexOp, K32V32, K64V64, Key};
pub use order::{Order, Ties};
pub use vqargsort::{
    arg_partial_sort, arg_select, arg_sort, arg_sort_with_scratch, order_indices_with_scratch,
};
pub use vqsort::{partial_sort, partition_by_pivot, select, sort};
