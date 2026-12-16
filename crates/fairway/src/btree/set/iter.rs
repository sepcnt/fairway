use super::TreeKey;
use crate::btree::{leaf::MAX_SET_KEYS, map::Iter};
use core::ops::Range;

pub(super) struct Keys<'a, K: TreeKey> {
    // Refilling may borrow the tree cursor and overwrite every key. Keep that
    // storage separate so the caller can keep the live slots in registers.
    leaf: Box<LeafBuffer<'a, K>>,
    live: Range<usize>,
}

// Native decoders write whole vector rows. Keep the first row on a cache line.
#[repr(C, align(64))]
struct LeafBuffer<'a, K: TreeKey> {
    keys: [K; MAX_SET_KEYS],
    inner: Iter<'a, K, ()>,
}

impl<K: TreeKey> LeafBuffer<'_, K> {
    #[inline(never)]
    fn refill(&mut self) -> usize {
        self.inner
            .front_run()
            .map_or(0, |run| run.copy_keys(&mut self.keys))
    }
}

impl<'a, K: TreeKey> Keys<'a, K> {
    #[inline]
    pub(super) fn new(inner: Iter<'a, K, ()>) -> Self {
        Self {
            leaf: Box::new(LeafBuffer {
                inner,
                keys: [K::from_storage(0); MAX_SET_KEYS],
            }),
            live: 0..0,
        }
    }
}

impl<K: TreeKey> Iterator for Keys<'_, K> {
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

impl<K: TreeKey> DoubleEndedIterator for Keys<'_, K> {
    fn next_back(&mut self) -> Option<K> {
        self.leaf
            .inner
            .next_back()
            .map(|(k, ())| k)
            .or_else(|| self.live.next_back().map(|i| self.leaf.keys[i]))
    }
}

impl<K: TreeKey> ExactSizeIterator for Keys<'_, K> {
    fn len(&self) -> usize {
        self.live.len() + self.leaf.inner.len()
    }
}
