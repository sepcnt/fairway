//! Shared scalar word operations and row access.
use crate::algo::CopyOutput;
use fearless_simd::prelude::*;
pub(super) trait Word:
    SimdIntElement + core::ops::Shl<u32, Output = Self> + core::ops::Shr<u32, Output = Self>
{
    type V128<S: Simd>: SimdInt<S, Element = Self>;
    type V256<S: Simd>: SimdInt<S, Element = Self>;
    type V512<S: Simd>: SimdInt<S, Element = Self>;
    const WIDTH: usize;
    const ONES: Self;

    fn wrapping_sub(self, rhs: Self) -> Self;
    fn wrapping_add(self, rhs: Self) -> Self;
}

macro_rules! words {
    ($($ty:ty => $v128:ident, $v256:ident, $v512:ident);+) => {$(
        impl Word for $ty {
            type V128<S: Simd> = fearless_simd::$v128<S>;
            type V256<S: Simd> = fearless_simd::$v256<S>;
            type V512<S: Simd> = fearless_simd::$v512<S>;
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
words!(
    u8 => u8x16, u8x32, u8x64;
    u16 => u16x8, u16x16, u16x32;
    u32 => u32x4, u32x8, u32x16;
    u64 => u64x2, u64x4, u64x8
);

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

// All dispatch paths pass nonzero dimensions. Bound the entire batch
// before writing its first row, even for a non-native lane count.
#[inline(always)]
pub(super) fn block_pairs<'a, T: Word, O>(
    input: &'a [T],
    output: &'a mut [O],
    lanes: usize,
    blocks: usize,
    bits: usize,
    inverse: bool,
) -> Option<impl Iterator<Item = (&'a [T], &'a mut [O])>> {
    let raw = lanes.checked_mul(T::WIDTH)?;
    let packed = lanes.checked_mul(bits)?;
    let (read, write) = if inverse {
        (packed, raw)
    } else {
        (raw, packed)
    };
    let src = input.get(..read.checked_mul(blocks)?)?;
    let dst = output.get_mut(..write.checked_mul(blocks)?)?;
    Some(src.chunks_exact(read).zip(dst.chunks_exact_mut(write)))
}
