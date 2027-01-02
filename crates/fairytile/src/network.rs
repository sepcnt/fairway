//! Bind a static comparison graph to live rows in the calling ISA.
use crate::{
    dispatch::backend,
    register::{compare_exchange_xor, xor_lanes},
};
/// Register operations for a fixed sorting network. The reverse operand is the
/// literal XOR mask (group size minus one); distance is a power of two.
pub trait NetworkLanes<V: Copy> {
    fn sort2(a: V, b: V) -> (V, V);
    fn reverse_keys<const XOR: usize>(row: V) -> V;
    fn sort_pairs_distance<const D: usize>(row: V) -> V;
    fn sort_pairs_reverse<const XOR: usize>(row: V) -> V;
}

/// One logical key per SIMD lane.
// An unrolled network repeats these primitives hundreds of times. In
// debug builds inlining them also reserves a stack slot for each temporary.
pub struct KeyLanes<S, const DESC: bool>(core::marker::PhantomData<S>);
impl<S: backend::prelude::Simd, V: backend::prelude::SimdBase<S, Element: Ord>, const DESC: bool>
    NetworkLanes<V> for KeyLanes<S, DESC>
{
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sort2(a: V, b: V) -> (V, V) {
        // NEON has no integer 64-bit min/max. Share one comparison
        // between both results, including when a row spans registers.
        #[cfg(target_arch = "aarch64")]
        if size_of::<V::Element>() == 8 {
            use backend::prelude::Select;
            let swap = if DESC { a.simd_lt(b) } else { a.simd_gt(b) };
            return (swap.select(b, a), swap.select(a, b));
        }
        let lo = a.min(b);
        let hi = a.max(b);
        if DESC { (hi, lo) } else { (lo, hi) }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn reverse_keys<const XOR: usize>(row: V) -> V {
        xor_lanes::<S, V, XOR>(row)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sort_pairs_reverse<const XOR: usize>(row: V) -> V {
        compare_exchange_xor::<S, V, XOR, DESC>(row)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sort_pairs_distance<const D: usize>(row: V) -> V {
        compare_exchange_xor::<S, V, D, DESC>(row)
    }
}
/// Lower a capped word tile to row values without a padded backing array.
#[inline(always)]
pub fn capped_base_case<
    S: backend::prelude::Simd,
    V: backend::prelude::SimdBase<S, Element: Ord>,
    const WIDTH: usize,
    const ROWS: usize,
    const DESC: bool,
>(
    s: S,
    keys: &mut [V::Element],
    padding: V::Element,
    load_prefix: impl Fn(&[V::Element], V::Element) -> V,
    store_n: impl Fn(V, &mut [V::Element]),
) {
    macro_rules! memory {
        (load, $words:expr) => {
            V::from_slice(s, $words)
        };
        (store, $row:expr, $words:expr) => {
            $row.store_slice($words)
        };
        (load_n, $words:expr) => {
            load_prefix($words, padding)
        };
        (store_n, $row:expr, $words:expr) => {
            store_n($row, $words)
        };
        (pad) => {
            V::splat(s, padding)
        };
    }
    macro_rules! tile {
        ($rows:literal, $lanes:literal, $head:literal) => {
            crate::sorting_network!(
                rows = $rows, lanes = $lanes, full_head = $head,
                ops = KeyLanes<S, DESC>, keys = keys, memory = memory!,
            )
        };
    }
    match (ROWS, WIDTH) {
        (2, 8) => tile!(2, 8, 1),
        (4, 8) => tile!(4, 8, 2),
        (8, 8) => tile!(8, 8, 4),
        (16, 2) => tile!(16, 2, 8),
        (8, 2) => tile!(8, 2, 0),
        (1, 4) => tile!(1, 4, 0),
        (2, 4) => tile!(2, 4, 1),
        (4, 4) => tile!(4, 4, 2),
        (8, 4) => tile!(8, 4, 4),
        (16, 4) => tile!(16, 4, 8),
        (16, 8) => tile!(16, 8, 8),
        (16, 16) => tile!(16, 16, 8),
        _ => unreachable!("unsupported capped base case"),
    }
}
