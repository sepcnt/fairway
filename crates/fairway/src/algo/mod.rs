//! Safe portable SIMD slice algorithms, grouped like Highway contrib/algo.
mod copy;
mod count;
mod element;
mod find;
mod is_sorted;
mod minmax;
mod transform;
mod unique;
pub use copy::{
    CopyElement, CopyOutput, CopyPredicate, Equal, ReverseSpanElement, copy, copy_if, fill,
    reverse_span,
};
pub use count::{count, count_if};
pub(crate) use element::sorted_vectors;
pub use element::{FindElement, FindPredicate, GreaterThan};
pub use find::{all_of, any_of, equal_span, find, find_if, find_last, find_last_if, none_of};
pub use is_sorted::{IsSortedComparator, SortAscending, SortDescending, is_sorted, is_sorted_by};
pub use minmax::{
    MinMaxElement, index_of_max, index_of_min, index_of_min_max, max_value, min_max_value,
    min_value,
};
pub use transform::{
    ForeachVisitor, GenerateElement, GenerateKernel, TransformElement, TransformKernel, foreach,
    generate, replace, replace_if, transform, transform1, transform2,
};
pub use unique::{UniqueElement, all_unique, unique};
