//! Ordered set algebra. Like SetIter these adapters yield decoded keys.
use super::{BTreeMap, BTreeSet, SetIter, TreeKey};
use core::{
    cmp::Ordering,
    iter::{FusedIterator, Peekable},
    ops::{BitAnd, BitOr, BitXor, Sub},
};
use std::alloc::Allocator;

impl<K: TreeKey, A: Allocator + Clone> BTreeSet<K, A> {
    /// Keys present in either set, in ascending order, without duplicates.
    ///
    /// ```
    /// use fairway::btree::BTreeSet;
    /// let a=BTreeSet::from([1u32,2,3]);
    /// let b=BTreeSet::from([2,4]);
    /// assert!(a.union(&b).eq([1,2,3,4]));
    /// assert!(a.difference(&b).eq([1,3]));
    /// assert_eq!(&a & &b,BTreeSet::from([2]));
    /// assert_eq!(&a ^ &b,BTreeSet::from([1,3,4]));
    /// ```
    pub fn union<'a>(&'a self, other: &'a Self) -> Union<'a, K, A> {
        self.merge::<true, true, true>(other)
    }

    /// Keys present in both sets, in ascending order.
    pub fn intersection<'a>(&'a self, other: &'a Self) -> Intersection<'a, K, A> {
        self.merge::<false, true, false>(other)
    }

    /// Keys in this set but not in `other`, in ascending order.
    pub fn difference<'a>(&'a self, other: &'a Self) -> Difference<'a, K, A> {
        self.merge::<true, false, false>(other)
    }

    /// Keys present in exactly one set, in ascending order.
    pub fn symmetric_difference<'a>(&'a self, other: &'a Self) -> SymmetricDifference<'a, K, A> {
        self.merge::<true, false, true>(other)
    }

    /// Whether the sets have no key in common.
    pub fn is_disjoint(&self, other: &Self) -> bool {
        self.intersection(other).next().is_none()
    }

    /// Whether all keys of this set are in `other`.
    pub fn is_subset(&self, other: &Self) -> bool {
        self.len() <= other.len() && self.difference(other).next().is_none()
    }

    /// Whether this set contains every key of `other`.
    pub fn is_superset(&self, other: &Self) -> bool {
        other.is_subset(self)
    }

    // The three flags select which regions of the two sorted streams to
    // emit. Stop as soon as neither stream can contribute another key.
    fn merge<'a, const LEFT: bool, const BOTH: bool, const RIGHT: bool>(
        &'a self,
        other: &'a Self,
    ) -> Merge<'a, K, LEFT, BOTH, RIGHT, A> {
        Merge {
            a: self.iter().peekable(),
            b: other.iter().peekable(),
        }
    }

    // The merge has already established strict ordering.
    fn from_merge(alloc: A, keys: impl Iterator<Item = K>) -> Self {
        let keys = crate::collect_in(keys, alloc.clone());
        Self(BTreeMap::from_ordered(alloc, keys.len(), 1.0, |i| {
            (keys[i], ())
        }))
    }
}

/// Keys yielded by [`BTreeSet::union`].
pub type Union<'a, K, A = std::alloc::Global> = Merge<'a, K, true, true, true, A>;
/// Keys yielded by [`BTreeSet::intersection`].
pub type Intersection<'a, K, A = std::alloc::Global> = Merge<'a, K, false, true, false, A>;
/// Keys yielded by [`BTreeSet::difference`].
pub type Difference<'a, K, A = std::alloc::Global> = Merge<'a, K, true, false, false, A>;
/// Keys yielded by [`BTreeSet::symmetric_difference`].
pub type SymmetricDifference<'a, K, A = std::alloc::Global> = Merge<'a, K, true, false, true, A>;

#[derive(Clone)]
pub struct Merge<
    'a,
    K: TreeKey,
    const LEFT: bool,
    const BOTH: bool,
    const RIGHT: bool,
    A: Allocator + Clone = std::alloc::Global,
> {
    a: Peekable<SetIter<'a, K, A>>,
    b: Peekable<SetIter<'a, K, A>>,
}

impl<K: TreeKey, const LEFT: bool, const BOTH: bool, const RIGHT: bool, A: Allocator + Clone>
    Iterator for Merge<'_, K, LEFT, BOTH, RIGHT, A>
{
    type Item = K;
    #[inline]
    fn next(&mut self) -> Option<K> {
        let (a, b) = (&mut self.a, &mut self.b);
        loop {
            match (a.peek(), b.peek()) {
                (Some(x), Some(y)) => match x.cmp(y) {
                    Ordering::Less => {
                        let next = a.next();
                        if LEFT {
                            return next;
                        }
                    }
                    Ordering::Greater => {
                        let next = b.next();
                        if RIGHT {
                            return next;
                        }
                    }
                    Ordering::Equal => {
                        b.next();
                        let next = a.next();
                        if BOTH {
                            return next;
                        }
                    }
                },
                (Some(_), None) if LEFT => return a.next(),
                (None, Some(_)) if RIGHT => return b.next(),
                _ => return None,
            }
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (a, b) = (self.a.len(), self.b.len());
        if RIGHT {
            let min = if BOTH { a.max(b) } else { a.abs_diff(b) };
            (min, a.checked_add(b))
        } else if LEFT {
            (a.saturating_sub(b), Some(a))
        } else {
            (0, Some(a.min(b)))
        }
    }
}

impl<K: TreeKey, const L: bool, const B: bool, const R: bool, A: Allocator + Clone> FusedIterator
    for Merge<'_, K, L, B, R, A>
{
}

macro_rules! operator {
    ($trait:ident,$op:ident,$method:ident) => {
        impl<K: TreeKey, A: Allocator + Clone> $trait<&BTreeSet<K, A>> for &BTreeSet<K, A> {
            type Output = BTreeSet<K, A>;
            fn $op(self, rhs: &BTreeSet<K, A>) -> Self::Output {
                BTreeSet::from_merge(self.allocator().clone(), self.$method(rhs))
            }
        }
    };
}

operator!(BitOr, bitor, union);
operator!(BitAnd, bitand, intersection);
operator!(Sub, sub, difference);
operator!(BitXor, bitxor, symmetric_difference);

impl<
    K: TreeKey + core::fmt::Debug,
    const L: bool,
    const B: bool,
    const R: bool,
    A: Allocator + Clone,
> core::fmt::Debug for Merge<'_, K, L, B, R, A>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.clone()).finish()
    }
}
