//! Safe storage with the same base alignment as an upstream aligned table.

use core::ops::{Deref, DerefMut};

pub(super) struct AlignedSlots<T> {
    storage: Vec<T>,
    offset: usize,
    len: usize,
}

impl<T: Copy> AlignedSlots<T> {
    pub(super) fn new(len: usize, empty: T) -> Self {
        const ALIGN: usize = 128;
        let spare = ALIGN / core::mem::size_of::<T>() - 1;
        let storage = vec![empty; len + spare];
        let offset = storage.as_ptr().align_offset(ALIGN);
        Self {
            storage,
            offset,
            len,
        }
    }
}

impl<T> Deref for AlignedSlots<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.storage[self.offset..self.offset + self.len]
    }
}

impl<T> DerefMut for AlignedSlots<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.storage[self.offset..self.offset + self.len]
    }
}
