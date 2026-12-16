//! Shared scalar word operations and row access.
use crate::algo::CopyOutput;
use fearless_simd::prelude::*;
pub(super) trait Word:
    Copy
    + Default
    + core::ops::BitAnd<Output = Self>
    + core::ops::BitOr<Output = Self>
    + core::ops::Shl<u32, Output = Self>
    + core::ops::Shr<u32, Output = Self>
{
    const WIDTH: usize;
    const ONES: Self;

    fn wrapping_sub(self, rhs: Self) -> Self;
    fn wrapping_add(self, rhs: Self) -> Self;
}

macro_rules! words {
    ($($ty:ty),+) => {$(
        impl Word for $ty {
            const WIDTH: usize = Self::BITS as usize;
            const ONES: Self = Self::MAX;

            fn wrapping_sub(self, rhs: Self) -> Self {
                self.wrapping_sub(rhs)
            }

            fn wrapping_add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }
        }
    )+};
}
words!(u8, u16, u32, u64);

#[inline(always)]
pub(super) fn load_row<S: Simd, V: SimdBase<S>>(s: S, input: &[V::Element], row: usize) -> V {
    let start = row * V::LEN;
    V::from_slice(s, &input[start..start + V::LEN])
}

#[inline(always)]
pub(super) fn store_row<S: Simd, V: SimdBase<S>, O: CopyOutput<V::Element>>(
    output: &mut [O],
    row: usize,
    value: V,
) {
    let start = row * V::LEN;
    O::store_slice(&mut output[start..start + V::LEN], value.as_slice());
}
