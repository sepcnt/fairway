//! Constant-space victim permutations for work stealing.

use core::num::NonZeroU32;

/// Whether two nonzero integers share no factor other than one.
pub fn coprime_nonzero(a: NonZeroU32, b: NonZeroU32) -> bool {
    let (mut a, mut b) = (a.get(), b.get());
    if (a | b) & 1 == 0 {
        return false;
    }
    a >>= a.trailing_zeros();
    b >>= b.trailing_zeros();
    loop {
        (a, b) = (a.max(b), a.min(b));
        if b == 1 {
            return true;
        }
        a -= b;
        if a == 0 {
            return false;
        }
        a >>= a.trailing_zeros();
    }
}

/// A cyclic permutation of worker indices using a stride coprime to the size.
#[derive(Clone, Copy)]
pub struct ShuffledIota {
    size: NonZeroU32,
    stride: NonZeroU32,
}

impl ShuffledIota {
    /// Construct a permutation with a stride seeded from the worker's index.
    pub fn new(size: NonZeroU32, seed: u32) -> Self {
        Self {
            size,
            stride: Self::find_stride(size, seed),
        }
    }

    /// Find the next coprime using the original odd-seed search. For a
    /// one- or two-element permutation, the stride is always one.
    pub fn find_stride(size: NonZeroU32, seed: u32) -> NonZeroU32 {
        if size.get() <= 2 {
            return NonZeroU32::MIN;
        }
        let increment = if size.get() & 1 == 0 { 2 } else { 1 };
        let mut candidate = seed | 1;
        loop {
            let value = NonZeroU32::new(candidate).unwrap_or(NonZeroU32::MIN);
            if coprime_nonzero(value, size) {
                return value;
            }
            candidate = candidate.checked_add(increment).unwrap_or(1);
        }
    }

    /// The next index after `current`, modulo the permutation size.
    #[inline]
    pub fn next_index(self, current: u32) -> u32 {
        Self::advance(self.size, self.stride, current)
    }

    /// Modular step using an already-selected stride.
    #[inline]
    pub fn advance(size: NonZeroU32, stride: NonZeroU32, current: u32) -> u32 {
        ((u64::from(current) + u64::from(stride.get())) % u64::from(size.get())) as u32
    }
}
