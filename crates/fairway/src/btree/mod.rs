//! Mutable B+ trees whose branches own their children directly.
mod branch;
mod cursor;
#[cfg(feature = "internal-inspect")]
#[doc(hidden)]
pub mod inspect;
mod key;
mod leaf;
mod map;
mod ops;
mod set;
mod shared;

pub use key::{EnumKey, TreeKey, TreeValue};
pub use leaf::split::InsertHint;
pub use map::{BTreeMap, Cursor, Iter, Range};
pub use set::BTreeSet;
pub use shared::{SharedTree, TreeHandle};

use key::BranchWord;
use leaf::Leaf;
const MAX_CHILDREN: usize = 17;
const MIN_CHILDREN: usize = MAX_CHILDREN.div_ceil(2);

type Slots<T> = [Option<Box<T>>; MAX_CHILDREN];

#[derive(Clone)]
enum Root<K: TreeKey> {
    Empty,
    Leaf(Box<Leaf>),
    Branch(Box<Branch<K>>),
}

#[derive(Clone)]
enum Children<K: TreeKey> {
    Leaves(Slots<Leaf>),
    Branches(Slots<Branch<K>>),
}

enum Child<K: TreeKey> {
    Leaf(Box<Leaf>),
    Branch(Box<Branch<K>>),
}

#[repr(C, align(64))]
#[derive(Clone)]
struct Branch<K: TreeKey> {
    separators: [K::Word; MAX_CHILDREN - 1],
    children: Children<K>,
    len: usize,
    minimum: K::Word,
}
