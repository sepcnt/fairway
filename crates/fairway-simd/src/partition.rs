use crate::Native;
use fearless_simd::{i32x4, i32x8, i64x4, prelude::*, u32x4, u32x8, u64x2, u64x4};

/// Stable two-way partition; returns the reordered lanes and the selected count.
pub trait Partition<S: Simd>: SimdBase<S> {
    fn partition(self, mask: Self::Mask) -> (Self, usize);
}
impl<S: Native> Partition<S> for i32x4<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        self.token().partition_i32x4(self, mask)
    }
}
impl<S: Native> Partition<S> for i32x8<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        self.token().partition_i32x8(self, mask)
    }
}
impl<S: Native> Partition<S> for u32x4<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        let (v, n) = self.token().partition_i32x4(self.cast_signed(), mask);
        (v.cast_unsigned(), n)
    }
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl Partition<fearless_simd::Avx512> for fearless_simd::u32x16<fearless_simd::Avx512> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        let (v, n) = crate::x86::partition_i32x16_compact(self.token(), self.cast_signed(), mask);
        (v.cast_unsigned(), n)
    }
}
impl<S: Native> Partition<S> for u32x8<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        let (v, n) = self.token().partition_i32x8(self.cast_signed(), mask);
        (v.cast_unsigned(), n)
    }
}
impl<S: Native> Partition<S> for i64x4<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        self.token().partition_i64x4(self, mask)
    }
}
impl<S: Native> Partition<S> for u64x4<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        let (v, n) = self.token().partition_i64x4(self.cast_signed(), mask);
        (v.cast_unsigned(), n)
    }
}
impl<S: Native> Partition<S> for u64x2<S> {
    #[inline(always)]
    fn partition(self, mask: Self::Mask) -> (Self, usize) {
        partition_lanes::<S, _>(self, mask.to_bitmask())
    }
}

#[inline(always)]
pub(crate) fn partition_lanes<S: Simd, V: SimdBase<S>>(values: V, bits: u64) -> (V, usize) {
    let count = bits.count_ones() as usize;
    let (mut yes, mut no) = (0, count);
    let mut packed = values;
    for (i, &lane) in values.as_slice().iter().enumerate() {
        let dst = if bits & (1 << i) != 0 {
            &mut yes
        } else {
            &mut no
        };
        packed[*dst] = lane;
        *dst += 1;
    }
    (packed, count)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
mod tables {
    #[repr(align(32))]
    #[derive(Clone, Copy)]
    pub(crate) struct Row(pub [Unit; UNITS]);
    #[cfg(target_arch = "aarch64")]
    type Unit = u8;
    #[cfg(not(target_arch = "aarch64"))]
    type Unit = i32;
    const UNITS: usize = 32 / core::mem::size_of::<Unit>();
    // AVX2 indexes dwords, NEON indexes bytes. Emit one complete, stable permutation per mask.
    const fn controls<const N: usize>(lanes: usize) -> [Row; N] {
        let mut table = [Row([0; UNITS]); N];
        let mut bits: usize = 0;
        while bits < N {
            let (mut yes, mut no) = (0, bits.count_ones() as usize);
            let mut i = 0;
            let width = UNITS / lanes;
            while i < lanes {
                let next = if bits & (1 << i) != 0 {
                    &mut yes
                } else {
                    &mut no
                };
                let mut j = 0;
                while j < width {
                    table[bits].0[*next * width + j] = (i * width + j) as Unit;
                    j += 1;
                }
                *next += 1;
                i += 1;
            }
            bits += 1;
        }
        table
    }
    pub(crate) static PARTITION_32: [Row; 256] = controls(8);
    pub(crate) static PARTITION_64: [Row; 16] = controls(4);
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) use tables::*;
