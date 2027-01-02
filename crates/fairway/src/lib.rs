//! Safe, runtime-dispatched counterparts to Highway contrib algorithms.
#![forbid(unsafe_code)]
#![doc = include_str!("../GUIDE.md")]

// Static backends need no target-feature trampoline.
macro_rules! typed_kernel {
    (@type Portable) => { fairytile::dispatch::Portable };
    (@type $backend:ident) => { fearless_simd::$backend };
    (Portable, $kernel:item) => {
        use fairytile::dispatch::Portable;
        $kernel
    };
    ($backend:ident, $($kernel:tt)*) => {
        fearless_simd::kernel!($($kernel)*);
    };
}

pub mod algo;
pub mod base64;
pub mod bit_pack;
pub mod btree;
pub mod crc;
pub mod delta;
pub mod dot;
pub mod float_distribution;
pub mod game_of_life;
pub mod hash;
pub mod iguana;
pub mod image;
pub mod intdiv;
pub mod mandelbrot;
pub mod math;
pub mod matvec;
pub mod random;
pub mod range_coder;
pub mod sort;
pub mod stream_triad;
pub mod sum;
pub mod sum_hex;
pub mod thread_pool;

/// Allocate initialized output for kernels that write through a safe slice.
#[inline]
fn filled_in<T: Clone, A: std::alloc::Allocator>(value: T, len: usize, alloc: A) -> Vec<T, A> {
    let mut data = Vec::with_capacity_in(len, alloc);
    data.resize(len, value);
    data
}

#[inline]
fn collect_in<T, A: std::alloc::Allocator>(
    values: impl IntoIterator<Item = T>,
    alloc: A,
) -> Vec<T, A> {
    let mut out = Vec::new_in(alloc);
    out.extend(values);
    out
}

mod slice;
pub use math::SimdFloatSlice;
pub use slice::{SimdSlice, SimdVec};

/// Import the slice and vector extension methods. All operations use runtime dispatch.
pub mod prelude {
    pub use crate::{SimdFloatSlice, SimdSlice, SimdVec, sort::Order};
}

/// Packed ordered collections with the same import layout as `std::collections`.
///
/// Keys are decoded by value. Map values can be borrowed or moved out.
///
/// ```
/// use fairway::collections::{BTreeMap, btree_map};
///
/// fn scores(map: &BTreeMap<u32, i64>) -> btree_map::Values<'_, u32, i64> {
///     map.values()
/// }
///
/// let map = BTreeMap::from([(3, 7), (1, 5)]);
/// assert!(scores(&map).copied().eq([5, 7]));
/// ```
pub mod collections {
    pub use crate::btree::{BTreeMap, BTreeSet, btree_map, btree_set};
}
