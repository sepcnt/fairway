//! Highway IsSorted; Rust exposes its comparator overload as is_sorted_by.
use super::FindElement;
use fearless_simd::prelude::*;
/// A strict ordering for adjacent-pair scans.
pub trait IsSortedComparator<T> {
    fn precedes(&self, left: T, right: T) -> bool;

    fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, left: V, right: V) -> V::Mask
    where
        T: SimdElement;
}

/// Strict less-than comparison, accepting non-decreasing order.
pub struct SortAscending;

/// Strict greater-than comparison, accepting non-increasing order.
pub struct SortDescending;

macro_rules! order {
    ($order:ident, $op:tt, $simd:ident) => {
        impl<T: PartialOrd> IsSortedComparator<T> for $order {
            #[inline(always)]
            fn precedes(&self, left: T, right: T) -> bool {
                left $op right
            }

            #[inline(always)]
            fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, left: V, right: V) -> V::Mask
            where
                T: SimdElement,
            {
                left.$simd(right)
            }
        }
    };
}
order!(SortAscending, <, simd_lt);
order!(SortDescending, >, simd_gt);

// Highway reports inversions in (successor, predecessor) order. For
// PartialOrd, reject incomparable pairs as well as strict inversions.
struct OutOfOrder;
impl<T: PartialOrd> IsSortedComparator<T> for OutOfOrder {
    #[inline(always)]
    fn precedes(&self, next: T, prev: T) -> bool {
        !matches!(
            prev.partial_cmp(&next),
            Some(core::cmp::Ordering::Less | core::cmp::Ordering::Equal)
        )
    }
    #[inline(always)]
    fn mask<S: Simd, V: SimdBase<S, Element = T>>(&self, next: V, prev: V) -> V::Mask
    where
        T: SimdElement,
    {
        !prev.simd_le(next)
    }
}

/// Like slice::is_sorted, require every adjacent pair to satisfy prev <= next.
pub fn is_sorted<T: FindElement + PartialOrd>(input: &[T]) -> bool {
    is_sorted_by(input, OutOfOrder)
}

/// Return whether no successor is ordered before its predecessor by compare.
pub fn is_sorted_by<T: FindElement>(input: &[T], compare: impl IsSortedComparator<T>) -> bool {
    input.len() < 2 || T::is_sorted(input, compare)
}
