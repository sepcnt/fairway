//! Single-column views. Forward reductions to the packed iterator rather
//! than taking the generic iterator's per-row next() loop.
use super::{IntoIter, Iter, TreeKey, TreeValue};
use core::iter::FusedIterator;
use std::alloc::Allocator;

/// Decoded keys of a borrowed map, in ascending order.
#[derive(Clone)]
pub struct Keys<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global>(
    pub(super) Iter<'a, K, V, A>,
);

/// Borrowed values of a map, in ascending key order.
#[derive(Clone)]
pub struct Values<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global>(
    pub(super) Iter<'a, K, V, A>,
);

/// Keys of a consumed map, in ascending order.
pub struct IntoKeys<K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global>(
    pub(super) IntoIter<K, V, A>,
);

/// Values of a consumed map, in ascending key order.
pub struct IntoValues<K: TreeKey, V: TreeValue, A: Allocator + Clone = std::alloc::Global>(
    pub(super) IntoIter<K, V, A>,
);

macro_rules! column {
    ($name:ident < $($a:lifetime,)? K, V >, $item:ty, $index:tt) => {
        impl<$($a,)? K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for $name<$($a,)? K, V, A> {
            fn default() -> Self {
                Self(Default::default())
            }
        }

        impl<$($a,)? K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for $name<$($a,)? K, V, A> {
            type Item = $item;

            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                self.0.next().map(|pair| pair.$index)
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.0.size_hint()
            }

            fn count(self) -> usize {
                self.len()
            }

            fn last(mut self) -> Option<Self::Item> {
                self.next_back()
            }

            fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, mut f: F) -> B {
                self.0.fold(init, move |acc, pair| f(acc, pair.$index))
            }
        }

        impl<$($a,)? K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for $name<$($a,)? K, V, A> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                self.0.next_back().map(|pair| pair.$index)
            }
        }
        impl<$($a,)? K: TreeKey, V: TreeValue, A: Allocator + Clone> ExactSizeIterator for $name<$($a,)? K, V, A> {}
        impl<$($a,)? K: TreeKey, V: TreeValue, A: Allocator + Clone> FusedIterator for $name<$($a,)? K, V, A> {}
    };
}

column!(Keys<'a, K, V>, K, 0);
column!(IntoKeys<K, V>, K, 0);
column!(IntoValues<K, V>, V, 1);

impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> Default for Values<'_, K, V, A> {
    fn default() -> Self {
        Self(Iter::default())
    }
}

impl<'a, K: TreeKey, V: TreeValue, A: Allocator + Clone> Iterator for Values<'a, K, V, A> {
    type Item = &'a V;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(|(_, value)| value)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
    fn count(self) -> usize {
        self.len()
    }
    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }
    #[inline(always)]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
        self.0.reduce_values::<false, _>(init, f)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> DoubleEndedIterator for Values<'_, K, V, A> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0.next_back().map(|(_, value)| value)
    }
    #[inline(always)]
    fn rfold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
        self.0.reduce_values::<true, _>(init, f)
    }
}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> ExactSizeIterator for Values<'_, K, V, A> {}
impl<K: TreeKey, V: TreeValue, A: Allocator + Clone> FusedIterator for Values<'_, K, V, A> {}
