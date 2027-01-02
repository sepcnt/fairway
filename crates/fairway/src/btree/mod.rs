//! Mutable B+ trees whose branches own their children directly.
use std::alloc::Allocator;
mod branch;
mod cursor;
mod entry;
mod extract;
#[cfg(feature = "internal-inspect")]
#[doc(hidden)]
pub mod inspect;
mod iter;
mod iter_mut;
mod key;
mod leaf;
mod map;
mod ops;
mod paths;
mod projections;
mod set;
mod shared;
mod traits;

pub use entry::{Entry, OccupiedEntry, VacantEntry};
pub use extract::ExtractIf;
pub use iter::IntoIter;
pub use iter_mut::{IterMut, RangeMut, ValuesMut};
pub use key::{EnumKey, TreeKey, TreeValue};
pub use map::{BTreeMap, Cursor, Iter, Range};
pub use set::{BTreeSet, SetIter};
pub use shared::{SharedTree, TreeHandle};

/// Map entries and iterators.
pub mod btree_map {
    pub use super::projections::{IntoKeys, IntoValues, Keys, Values};
    pub use super::{
        BTreeMap, Cursor, Entry, ExtractIf, IntoIter, Iter, IterMut, OccupiedEntry, Range,
        RangeMut, VacantEntry, ValuesMut,
    };
}

/// Set iterators and ordered set operations.
pub mod btree_set {
    pub use super::extract::SetExtractIf as ExtractIf;
    pub use super::set::{Difference, Intersection, Range, SymmetricDifference, Union};
    pub use super::{BTreeSet, SetIter as Iter};
    /// Consuming set iterator in ascending key order.
    pub type IntoIter<K, A = std::alloc::Global> = super::btree_map::IntoKeys<K, (), A>;
}

use key::BranchWord;
use leaf::Leaf;
const MAX_CHILDREN: usize = 17;
const MIN_CHILDREN: usize = MAX_CHILDREN.div_ceil(2);

type Slots<T, A> = [Option<Box<T, A>>; MAX_CHILDREN];

#[derive(Clone)]
enum Root<K: TreeKey, A: Allocator + Clone> {
    Empty,
    Leaf(Box<Leaf, A>),
    Branch(Box<Branch<K, A>, A>),
}

#[derive(Clone)]
enum Children<K: TreeKey, A: Allocator + Clone> {
    Leaves(Slots<Leaf, A>),
    Branches(Slots<Branch<K, A>, A>),
}

enum Child<K: TreeKey, A: Allocator + Clone> {
    Leaf(Box<Leaf, A>),
    Branch(Box<Branch<K, A>, A>),
}

// x86 scans full 64-byte separator rows. Keep them inside cache lines
// without imposing over-aligned branch allocations on NEON.
#[repr(C)]
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), repr(align(64)))]
#[derive(Clone)]
struct Branch<K: TreeKey, A: Allocator + Clone> {
    separators: [K::Word; MAX_CHILDREN - 1],
    children: Children<K, A>,
    len: usize,
    minimum: K::Word,
}
