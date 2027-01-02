//! Safe storage with the same base alignment as an upstream aligned table.

use core::ops::{Deref, DerefMut};
use std::alloc::Allocator;

pub(super) struct AlignedSlots<T, A: Allocator> {
    storage: Vec<T, A>,
    offset: usize,
    len: usize,
}

impl<T: Copy, A: Allocator> AlignedSlots<T, A> {
    pub(super) fn allocator(&self) -> &A {
        self.storage.allocator()
    }

    pub(super) fn new_in(len: usize, empty: T, alloc: A) -> Self {
        const ALIGN: usize = 128;
        let spare = ALIGN / core::mem::size_of::<T>() - 1;
        let storage = crate::filled_in(empty, len + spare, alloc);
        let offset = storage.as_ptr().align_offset(ALIGN);
        Self {
            storage,
            offset,
            len,
        }
    }
}

impl<T, A: Allocator> Deref for AlignedSlots<T, A> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.storage[self.offset..self.offset + self.len]
    }
}

impl<T, A: Allocator> DerefMut for AlignedSlots<T, A> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.storage[self.offset..self.offset + self.len]
    }
}
