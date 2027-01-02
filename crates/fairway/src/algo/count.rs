//! Highway contrib/algo/count-inl.h.
use super::{Equal, FindElement, FindPredicate, element::COUNT};
/// Count occurrences of value in input using the lane type's equality.
pub fn count<T: FindElement>(input: &[T], value: T) -> usize {
    count_if(input, Equal(value))
}

/// Count matching elements. Empty input returns zero.
pub fn count_if<T: FindElement>(input: &[T], predicate: impl FindPredicate<T>) -> usize {
    T::scan::<COUNT, _>(input, predicate)
}
