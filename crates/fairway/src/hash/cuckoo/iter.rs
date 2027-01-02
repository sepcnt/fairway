use super::Table;
use core::{iter::FusedIterator, slice};
use std::alloc::Allocator;

/// References to the stored keys, in slot order.
#[derive(Clone, Debug)]
pub struct Iter<'a> {
    slots: slice::Iter<'a, u32>,
    remaining: usize,
}

impl<A: Allocator> Table<A> {
    /// Visit keys in slot order, skipping empty slots.
    #[inline]
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            slots: self.slots.iter(),
            remaining: self.len,
        }
    }
}

impl<'a, A: Allocator> IntoIterator for &'a Table<A> {
    type Item = &'a u32;
    type IntoIter = Iter<'a>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> Iterator for Iter<'a> {
    type Item = &'a u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let key = self.slots.find(|&&x| x != u32::MAX)?;
        self.remaining -= 1;
        Some(key)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }

    fn count(self) -> usize {
        self.remaining
    }

    fn last(mut self) -> Option<Self::Item> {
        self.next_back()
    }

    #[inline]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
        self.slots.filter(|&&x| x != u32::MAX).fold(init, f)
    }
}

impl DoubleEndedIterator for Iter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        let key = self.slots.rfind(|&&x| x != u32::MAX)?;
        self.remaining -= 1;
        Some(key)
    }

    #[inline]
    fn rfold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
        self.slots.rev().filter(|&&x| x != u32::MAX).fold(init, f)
    }
}

impl ExactSizeIterator for Iter<'_> {}
impl FusedIterator for Iter<'_> {}
