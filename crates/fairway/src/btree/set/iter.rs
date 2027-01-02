use super::TreeKey;
use crate::btree::{leaf::MAX_SET_KEYS, map::Iter};
use core::iter::FusedIterator;
use std::alloc::Allocator;

/// Packed-key iteration over a borrowed set.
#[derive(Clone)]
pub struct Keys<'a, K: TreeKey, A: Allocator + Clone = std::alloc::Global> {
    // Refilling may borrow the tree cursor and overwrite every key. Keep that
    // storage separate so the caller can keep the live slots in registers.
    leaf: Box<LeafBuffer<'a, K, A>, A>,
    live: core::ops::Range<usize>,
}

// Native decoders write whole vector rows. Keep the first row on a cache line.
#[repr(C, align(64))]
#[derive(Clone)]
struct LeafBuffer<'a, K: TreeKey, A: Allocator + Clone> {
    keys: [K; MAX_SET_KEYS],
    inner: Iter<'a, K, (), A>,
}

impl<K: TreeKey, A: Allocator + Clone> LeafBuffer<'_, K, A> {
    #[inline(never)]
    fn refill(&mut self) -> usize {
        self.inner
            .front_run()
            .map_or(0, |run| run.copy_keys(&mut self.keys))
    }
}

impl<'a, K: TreeKey, A: Allocator + Clone> Keys<'a, K, A> {
    #[inline]
    pub(super) fn new(inner: Iter<'a, K, (), A>, alloc: A) -> Self {
        Self {
            leaf: Box::new_in(
                LeafBuffer {
                    inner,
                    keys: [K::from_storage(0); MAX_SET_KEYS],
                },
                alloc,
            ),
            live: 0..0,
        }
    }
}

impl<K: TreeKey, A: Allocator + Clone> Iterator for Keys<'_, K, A> {
    type Item = K;

    #[inline(always)]
    fn next(&mut self) -> Option<K> {
        if self.live.is_empty() {
            // A leaf can have 256 keys, but its last slot fits in a byte.
            let last = self.leaf.refill().checked_sub(1)? as u8;
            self.live = 0..usize::from(last) + 1;
        }
        let first = *self.leaf.keys[self.live.clone()].first()?;
        self.live.start += 1;
        Some(first)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len();
        (n, Some(n))
    }

    #[inline(always)]
    fn fold<B, F: FnMut(B, K) -> B>(self, init: B, mut f: F) -> B {
        let init = self.leaf.keys[self.live].iter().copied().fold(init, &mut f);
        self.leaf.inner.map(|(k, ())| k).fold(init, f)
    }
}

impl<K: TreeKey, A: Allocator + Clone> DoubleEndedIterator for Keys<'_, K, A> {
    fn next_back(&mut self) -> Option<K> {
        self.leaf
            .inner
            .next_back()
            .map(|(k, ())| k)
            .or_else(|| self.live.next_back().map(|i| self.leaf.keys[i]))
    }
}

impl<K: TreeKey, A: Allocator + Clone> ExactSizeIterator for Keys<'_, K, A> {
    fn len(&self) -> usize {
        self.live.len() + self.leaf.inner.len()
    }
}

impl<K: TreeKey, A: Allocator + Clone> FusedIterator for Keys<'_, K, A> {}

impl<K: TreeKey> Default for Keys<'_, K> {
    fn default() -> Self {
        Self::new(Iter::default(), std::alloc::Global)
    }
}

/// Decoded keys in a borrowed set range.
#[derive(Clone)]
pub struct Range<'a, K: TreeKey, A: Allocator + Clone = std::alloc::Global>(
    pub(super) crate::btree::Range<'a, K, (), A>,
);

impl<K: TreeKey, A: Allocator + Clone> Default for Range<'_, K, A> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<K: TreeKey, A: Allocator + Clone> Iterator for Range<'_, K, A> {
    type Item = K;
    fn next(&mut self) -> Option<K> {
        self.0.next().map(|(key, ())| key)
    }
    #[inline]
    fn fold<B, F: FnMut(B, K) -> B>(self, init: B, mut f: F) -> B {
        self.0.fold(init, |a, (key, ())| f(a, key))
    }
    fn last(mut self) -> Option<K> {
        self.next_back()
    }
}

impl<K: TreeKey, A: Allocator + Clone> DoubleEndedIterator for Range<'_, K, A> {
    fn next_back(&mut self) -> Option<K> {
        self.0.next_back().map(|(key, ())| key)
    }
}

impl<K: TreeKey, A: Allocator + Clone> FusedIterator for Range<'_, K, A> {}
