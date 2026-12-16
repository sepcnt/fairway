//! Highway contrib/algo/find-inl.h.
use super::{
    Equal, FindElement, FindPredicate,
    element::{FIRST, FIRST_FALSE, LAST},
};
/// Find the first occurrence of value.
pub fn find<T: FindElement>(input: &[T], value: T) -> Option<usize> {
    find_if(input, Equal(value))
}

/// Find the last occurrence of value.
pub fn find_last<T: FindElement>(input: &[T], value: T) -> Option<usize> {
    find_last_if(input, Equal(value))
}

/// Find the first matching element.
pub fn find_if<T: FindElement>(input: &[T], predicate: impl FindPredicate<T>) -> Option<usize> {
    let index = T::scan::<FIRST, _>(input, predicate);
    (index != input.len()).then_some(index)
}

/// Find the last matching element.
pub fn find_last_if<T: FindElement>(
    input: &[T],
    predicate: impl FindPredicate<T>,
) -> Option<usize> {
    let index = T::scan::<LAST, _>(input, predicate);
    (index != input.len()).then_some(index)
}

/// Return whether at least one element matches.
pub fn any_of<T: FindElement>(input: &[T], predicate: impl FindPredicate<T>) -> bool {
    find_if(input, predicate).is_some()
}

/// Return whether no elements match.
pub fn none_of<T: FindElement>(input: &[T], predicate: impl FindPredicate<T>) -> bool {
    !any_of(input, predicate)
}

/// Return whether every element matches, including empty input.
pub fn all_of<T: FindElement>(input: &[T], predicate: impl FindPredicate<T>) -> bool {
    T::scan::<FIRST_FALSE, _>(input, predicate) == input.len()
}

/// Compare both slices using the element type's equality.
pub fn equal_span<T: FindElement>(left: &[T], right: &[T]) -> bool {
    left.len() == right.len() && T::equal_span(left, right)
}
