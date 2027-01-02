use crate::{
    algo::{self, FindElement, MinMaxElement, UniqueElement},
    dot::DotElement,
    sort::{self, CachedKey, IndexKey, Key, Order, Ties},
    sum::SumElement,
};
use std::alloc::{Allocator, Global};

/// SIMD operations on ordinary slices. Import with `use fairway::prelude::*;`.
/// Method names are prefixed to avoid collisions with inherent slice methods.
///
/// ```
/// use fairway::prelude::*;
/// let mut xs = [9u32, 3, 5, 2];
/// let (left, mid, right) = xs.simd_select_nth_unstable(2);
/// assert_eq!(*mid, 5);
/// assert!(left.iter().all(|x| x <= mid));
/// assert_eq!(right, [9]);
/// xs.simd_sort_unstable();
/// assert_eq!(xs, [2, 3, 5, 9]);
/// ```
pub trait SimdSlice<T> {
    /// Stable ascending sort. Equal keys retain their input order.
    ///
    /// Integers use the in-place sorting network and partition kernels.
    /// Signed zeros are ties. NaNs come last and retain their payloads.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let mut samples = [1.0f32, 0.0, -0.0, -1.0];
    /// samples.simd_sort();
    /// assert_eq!(samples.map(f32::to_bits), [-1.0f32, 0.0, -0.0, 1.0].map(f32::to_bits));
    /// ```
    #[inline]
    fn simd_sort(&mut self)
    where
        T: Key,
    {
        self.simd_sort_in(Order::Ascending)
    }

    /// Stable sort in the requested direction. NaNs are last in either order.
    fn simd_sort_in(&mut self, order: Order)
    where
        T: Key;

    /// Sort ascending, in place. Ties may be reordered. NaNs come last.
    fn simd_sort_unstable(&mut self)
    where
        T: Key;
    /// Sort in the specified order, with NaNs last in either direction.
    fn simd_sort_unstable_in(&mut self, order: Order)
    where
        T: Key;
    /// Stably sort records by a cached key, as in [`slice::sort_by_cached_key`].
    /// Calls `key` at most once per record, before moving any records.
    /// The records themselves need not implement `Copy`, `Clone` or `Ord`.
    /// Equal keys (including signed zeros) retain their order. NaNs come last.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let mut names = ["kiwi", "pear", "fig"].map(String::from);
    /// names.simd_sort_by_cached_key(String::len);
    /// assert_eq!(names, ["fig", "kiwi", "pear"]);
    /// ```
    #[inline]
    fn simd_sort_by_cached_key<K: CachedKey, F: FnMut(&T) -> K>(&mut self, key: F) {
        self.simd_sort_by_cached_key_in(key, Order::Ascending)
    }

    /// Like [`Self::simd_sort_by_cached_key`], with explicit key order.
    /// Descending order changes neither the tie order nor the placement of NaNs.
    fn simd_sort_by_cached_key_in<K: CachedKey, F: FnMut(&T) -> K>(&mut self, key: F, order: Order);

    /// Sort just the smallest `k` elements. Returns the sorted prefix and
    /// the remaining unordered elements. Panics when `k > self.len()`.
    #[inline]
    fn simd_partial_sort_unstable(&mut self, k: usize) -> (&mut [T], &mut [T])
    where
        T: Key,
    {
        self.simd_partial_sort_unstable_in(k, Order::Ascending)
    }

    /// Like `simd_partial_sort_unstable`, but choose the order of the prefix.
    fn simd_partial_sort_unstable_in(&mut self, k: usize, order: Order) -> (&mut [T], &mut [T])
    where
        T: Key;

    /// Return the indices in ascending order without moving the keys.
    /// Equal keys retain input order.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// assert_eq!([4u32, 2, 4, 1].simd_argsort(), [3, 1, 0, 2]);
    /// ```
    #[inline]
    fn simd_argsort(&self) -> Vec<usize>
    where
        T: IndexKey,
    {
        self.simd_argsort_in(Order::Ascending)
    }

    /// Return a stable index permutation in the specified order.
    fn simd_argsort_in(&self, order: Order) -> Vec<usize>
    where
        T: IndexKey;

    /// Return indices in ascending order. Equal keys may be reordered.
    #[inline]
    fn simd_argsort_unstable(&self) -> Vec<usize>
    where
        T: IndexKey,
    {
        self.simd_argsort_unstable_in(Order::Ascending)
    }

    /// Return an unstable index permutation in the specified order.
    fn simd_argsort_unstable_in(&self, order: Order) -> Vec<usize>
    where
        T: IndexKey;

    /// Stably sort indices into a reusable buffer, returning one index per key.
    /// Panics if the buffer is shorter than the slice.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let mut out = [usize::MAX; 5];
    /// let indices = [4i32, 1, 4].simd_argsort_into(&mut out);
    /// assert_eq!(indices, [1, 0, 2]);
    /// assert_eq!(out[3], usize::MAX);
    /// ```
    fn simd_argsort_into<'a>(&self, out: &'a mut [usize]) -> &'a mut [usize]
    where
        T: IndexKey;

    /// Like [`Self::simd_argsort_into`], but ties may be reordered.
    fn simd_argsort_unstable_into<'a>(&self, out: &'a mut [usize]) -> &'a mut [usize]
    where
        T: IndexKey;

    /// Partition around the element of ascending rank `index`. Panics out of bounds.
    fn simd_select_nth_unstable(&mut self, index: usize) -> (&mut [T], &mut T, &mut [T])
    where
        T: Key;
    /// Select by rank in the specified order. Panics out of bounds.
    fn simd_select_nth_unstable_in(
        &mut self,
        index: usize,
        order: Order,
    ) -> (&mut [T], &mut T, &mut [T])
    where
        T: Key;
    /// Index of the first element equal to `value`.
    fn simd_position(&self, value: &T) -> Option<usize>
    where
        T: FindElement;

    /// Index of the last element equal to `value`.
    fn simd_rposition(&self, value: &T) -> Option<usize>
    where
        T: FindElement;

    /// Whether any element is equal to `value`.
    fn simd_contains(&self, value: &T) -> bool
    where
        T: FindElement;
    /// Number of elements equal to `value`.
    fn simd_count(&self, value: &T) -> usize
    where
        T: FindElement;
    /// Nondecreasing under PartialOrd. An incomparable adjacent pair is not sorted.
    fn simd_is_sorted(&self) -> bool
    where
        T: FindElement + PartialOrd;
    /// Sum the slice, returning zero for an empty slice.
    /// Integer addition wraps. Floating-point reduction order depends on SIMD width.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// assert_eq!([1i32, 2, 3].simd_sum(), 6);
    /// ```
    fn simd_sum(&self) -> T
    where
        T: SumElement;

    /// Inner product over the common prefix, like `iter().zip(other)`.
    /// Integer results wrap in 32 bits. Floating-point order and rounding
    /// can differ from a scalar loop.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let dot: i32 = [2i16, 3, 4].simd_dot(&[5, 6]);
    /// assert_eq!(dot, 28);
    /// ```
    fn simd_dot<U>(&self, other: &[U]) -> T::Output
    where
        T: DotElement<U>;

    /// Minimum value, or None on an empty slice.
    fn simd_min(&self) -> Option<T>
    where
        T: MinMaxElement + Ord;
    /// Maximum value, or None on an empty slice.
    fn simd_max(&self) -> Option<T>
    where
        T: MinMaxElement + Ord;
    /// Both extrema in one pass, or None on an empty slice.
    fn simd_min_max(&self) -> Option<(T, T)>
    where
        T: MinMaxElement + Ord;

    /// Copy the matching elements in order, without changing the source.
    /// Like `iter().copied().filter(keep).collect::<Vec<_>>()`, this calls
    /// the predicate once per element in order. For reusable storage see
    /// [`SimdVec::simd_extend_filtered`].
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let evens = [1, 4, 3, 2].simd_filter_to_vec(|&n| n % 2 == 0);
    /// assert_eq!(evens, [4, 2]);
    /// ```
    fn simd_filter_to_vec(&self, keep: impl FnMut(&T) -> bool) -> Vec<T>
    where
        T: FindElement;

    /// Like [`simd_filter_to_vec`](Self::simd_filter_to_vec), allocating the result in `alloc`.
    fn simd_filter_to_vec_in<A: Allocator>(
        &self,
        keep: impl FnMut(&T) -> bool,
        alloc: A,
    ) -> Vec<T, A>
    where
        T: FindElement;

    /// Whether any two consecutive values compare equal.
    fn simd_has_adjacent_duplicates(&self) -> bool
    where
        T: UniqueElement;

    /// Compact adjacent equal runs in place and return the retained prefix.
    /// The suffix is unspecified. Use [`SimdVec::simd_dedup`] to shrink a vector.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let mut data = [3i32, 3, 1, 3];
    /// assert!(data.simd_has_adjacent_duplicates());
    /// assert_eq!(data.simd_dedup_prefix(), [3, 1, 3]);
    /// ```
    fn simd_dedup_prefix(&mut self) -> &mut [T]
    where
        T: UniqueElement;
}

impl<T> SimdSlice<T> for [T] {
    #[inline]
    fn simd_sort_in(&mut self, order: Order)
    where
        T: Key,
    {
        sort::sort_in(self, order)
    }

    #[inline]
    fn simd_sort_unstable(&mut self)
    where
        T: Key,
    {
        sort::sort_unstable_in(self, Order::Ascending)
    }
    #[inline]
    fn simd_sort_unstable_in(&mut self, order: Order)
    where
        T: Key,
    {
        sort::sort_unstable_in(self, order)
    }
    #[inline]
    fn simd_sort_by_cached_key_in<K: CachedKey, F: FnMut(&T) -> K>(
        &mut self,
        key: F,
        order: Order,
    ) {
        sort::sort_by_cached_key(self, key, order)
    }

    #[inline]
    fn simd_partial_sort_unstable_in(&mut self, k: usize, order: Order) -> (&mut [T], &mut [T])
    where
        T: Key,
    {
        sort::partial_sort_unstable_in(self, k, order)
    }

    #[inline]
    fn simd_argsort_in(&self, order: Order) -> Vec<usize>
    where
        T: IndexKey,
    {
        sort::sorted_indices(self, order, Ties::OriginalOrder)
    }

    #[inline]
    fn simd_argsort_unstable_in(&self, order: Order) -> Vec<usize>
    where
        T: IndexKey,
    {
        sort::sorted_indices(self, order, Ties::Arbitrary)
    }

    #[inline]
    fn simd_argsort_into<'a>(&self, out: &'a mut [usize]) -> &'a mut [usize]
    where
        T: IndexKey,
    {
        sort::arg_sort(self, out, Order::Ascending, Ties::OriginalOrder)
    }

    #[inline]
    fn simd_argsort_unstable_into<'a>(&self, out: &'a mut [usize]) -> &'a mut [usize]
    where
        T: IndexKey,
    {
        sort::arg_sort(self, out, Order::Ascending, Ties::Arbitrary)
    }

    #[inline]
    fn simd_select_nth_unstable(&mut self, index: usize) -> (&mut [T], &mut T, &mut [T])
    where
        T: Key,
    {
        sort::select_nth_unstable_in(self, index, Order::Ascending)
    }
    #[inline]
    fn simd_select_nth_unstable_in(
        &mut self,
        index: usize,
        order: Order,
    ) -> (&mut [T], &mut T, &mut [T])
    where
        T: Key,
    {
        sort::select_nth_unstable_in(self, index, order)
    }
    #[inline]
    fn simd_position(&self, value: &T) -> Option<usize>
    where
        T: FindElement,
    {
        algo::find(self, *value)
    }

    #[inline]
    fn simd_rposition(&self, value: &T) -> Option<usize>
    where
        T: FindElement,
    {
        algo::find_last(self, *value)
    }

    #[inline]
    fn simd_contains(&self, value: &T) -> bool
    where
        T: FindElement,
    {
        self.simd_position(value).is_some()
    }
    #[inline]
    fn simd_count(&self, value: &T) -> usize
    where
        T: FindElement,
    {
        algo::count(self, *value)
    }
    #[inline]
    fn simd_is_sorted(&self) -> bool
    where
        T: FindElement + PartialOrd,
    {
        algo::is_sorted(self)
    }
    #[inline]
    fn simd_sum(&self) -> T
    where
        T: SumElement,
    {
        T::sum(self)
    }

    #[inline]
    fn simd_dot<U>(&self, other: &[U]) -> T::Output
    where
        T: DotElement<U>,
    {
        T::dot(self, other)
    }

    #[inline]
    fn simd_min(&self) -> Option<T>
    where
        T: MinMaxElement + Ord,
    {
        (!self.is_empty()).then(|| algo::min_value(self))
    }
    #[inline]
    fn simd_max(&self) -> Option<T>
    where
        T: MinMaxElement + Ord,
    {
        (!self.is_empty()).then(|| algo::max_value(self))
    }
    #[inline]
    fn simd_min_max(&self) -> Option<(T, T)>
    where
        T: MinMaxElement + Ord,
    {
        (!self.is_empty()).then(|| algo::min_max_value(self))
    }

    #[inline]
    fn simd_filter_to_vec(&self, keep: impl FnMut(&T) -> bool) -> Vec<T>
    where
        T: FindElement,
    {
        self.simd_filter_to_vec_in(keep, Global)
    }

    #[inline]
    fn simd_filter_to_vec_in<A: Allocator>(
        &self,
        keep: impl FnMut(&T) -> bool,
        alloc: A,
    ) -> Vec<T, A>
    where
        T: FindElement,
    {
        let mut out = Vec::with_capacity_in(self.len(), alloc);
        out.simd_extend_filtered(self, keep);
        out
    }

    #[inline]
    fn simd_has_adjacent_duplicates(&self) -> bool
    where
        T: UniqueElement,
    {
        !algo::all_unique(self)
    }

    #[inline]
    fn simd_dedup_prefix(&mut self) -> &mut [T]
    where
        T: UniqueElement,
    {
        let len = algo::unique(self);
        &mut self[..len]
    }
}

/// SIMD operations that change the length of a vector.
///
/// ```
/// use fairway::prelude::*;
/// let mut v = vec![3i32, 3, 1, 4, 4, 3];
/// v.simd_dedup();
/// assert_eq!(v, [3, 1, 4, 3]);
/// v.simd_retain(|&x| x > 1);
/// assert_eq!(v, [3, 4, 3]);
/// ```
pub trait SimdVec<T> {
    /// Append matching elements from a slice, retaining existing entries.
    /// Visits each source element once, in order. If the predicate panics,
    /// already appended blocks remain in the vector.
    ///
    /// ```
    /// use fairway::prelude::*;
    /// let mut dst = vec![99];
    /// dst.simd_extend_filtered(&[2, 5, 3, 7], |&x| x > 3);
    /// assert_eq!(dst, [99, 5, 7]);
    /// ```
    fn simd_extend_filtered(&mut self, input: &[T], keep: impl FnMut(&T) -> bool)
    where
        T: FindElement;

    /// Like [`Vec::dedup`], keep the first element of each adjacent equal run.
    fn simd_dedup(&mut self)
    where
        T: UniqueElement;

    /// Like [`Vec::retain`], visit each element once in order and keep matches.
    /// SIMD compacts the selected lanes. The closure can capture mutable state.
    fn simd_retain(&mut self, keep: impl FnMut(&T) -> bool)
    where
        T: FindElement;

    /// Like [`Vec::retain_mut`], allow the predicate to modify each element.
    /// If the predicate panics, the current packet and the unread suffix remain.
    fn simd_retain_mut(&mut self, keep: impl FnMut(&mut T) -> bool)
    where
        T: FindElement;
}

impl<T, A: Allocator> SimdVec<T> for Vec<T, A> {
    #[inline]
    fn simd_extend_filtered(&mut self, input: &[T], keep: impl FnMut(&T) -> bool)
    where
        T: FindElement,
    {
        T::extend_filtered(self, input, keep)
    }

    #[inline]
    fn simd_dedup(&mut self)
    where
        T: UniqueElement,
    {
        let len = algo::unique(self);
        self.truncate(len);
    }

    #[inline]
    fn simd_retain(&mut self, mut keep: impl FnMut(&T) -> bool)
    where
        T: FindElement,
    {
        self.simd_retain_mut(|x| keep(x))
    }

    #[inline]
    fn simd_retain_mut(&mut self, keep: impl FnMut(&mut T) -> bool)
    where
        T: FindElement,
    {
        T::retain_mut(self, keep)
    }
}
