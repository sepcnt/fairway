// SPDX-License-Identifier: Apache-2.0 OR MIT

use core::mem::MaybeUninit;

mod sealed {
    #[allow(unnameable_types)] // Deliberately sealed to the two valid layouts.
    pub trait CompressDestination<T> {}
    impl<T> CompressDestination<T> for T {}
    impl<T> CompressDestination<T> for core::mem::MaybeUninit<T> {}
}

/// Same-layout initialized or uninitialized slots for a SIMD store.
pub trait CompressDestination<T>: sealed::CompressDestination<T> {}
impl<T> CompressDestination<T> for T {}
impl<T> CompressDestination<T> for MaybeUninit<T> {}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod x86 {
    use crate::x86::arch;

    use super::CompressDestination;
    use fearless_simd::{
        Avx512, i16x32, i32x16, i64x8, mask8x64, mask16x32, mask32x16, mask64x8, prelude::*, u8x64,
        u16x32, u32x16, u64x8,
    };

    macro_rules! exact_store {
        (@bits u64, $mask:expr) => { $mask };
        (@bits $bits:ident, $mask:expr) => { $mask as $bits };
        (@prefix u64, $count:expr) => { ((1u128 << $count) - 1) as u64 };
        (@prefix $bits:ident, $count:expr) => { ((1u64 << $count) - 1) as $bits };
        ($name:ident, $word:ty, $vector:ident, $mask:ident, $bits:ident, $compress:ident, $store:ident) => {
            /// Stably write exactly the selected lanes, returning the count and unused destination.
            /// If it cannot fit, leave the destination unchanged and return None.
            #[inline(always)]
            pub fn $name<D: CompressDestination<$word>>(
                s: Avx512,
                values: $vector<Avx512>,
                mask: $mask<Avx512>,
                destination: &mut [D],
            ) -> Option<(usize, &mut [D])> {
                let bits = exact_store!(@bits $bits, mask.to_bitmask());
                let count = bits.count_ones() as usize;
                let (prefix, rest) = destination.split_at_mut_checked(count)?;
                fearless_simd::kernel!(
                    #[inline(always)]
                    fn store(
                        _token: Avx512,
                        values: $vector<Avx512>,
                        bits: $bits,
                        count: usize,
                        ptr: *mut $word,
                    ) {
                        let compacted = arch::$compress(bits, values.cast_signed().into());
                        let prefix = exact_store!(@prefix $bits, count);
                        // SAFETY: ptr comes from an exclusive prefix of count same-layout
                        // slots. Only those slots are enabled; an empty mask accesses none.
                        unsafe { arch::$store(ptr.cast(), prefix, compacted) };
                    }
                );
                store(s, values, bits, count, prefix.as_mut_ptr().cast());
                Some((count, rest))
            }
        };
    }

    exact_store!(
        compress_store_u8x64,
        u8,
        u8x64,
        mask8x64,
        u64,
        _mm512_maskz_compress_epi8,
        _mm512_mask_storeu_epi8
    );
    exact_store!(
        compress_store_i16x32,
        i16,
        i16x32,
        mask16x32,
        u32,
        _mm512_maskz_compress_epi16,
        _mm512_mask_storeu_epi16
    );
    exact_store!(
        compress_store_u16x32,
        u16,
        u16x32,
        mask16x32,
        u32,
        _mm512_maskz_compress_epi16,
        _mm512_mask_storeu_epi16
    );
    exact_store!(
        compress_store_i32x16,
        i32,
        i32x16,
        mask32x16,
        u16,
        _mm512_maskz_compress_epi32,
        _mm512_mask_storeu_epi32
    );
    exact_store!(
        compress_store_u32x16,
        u32,
        u32x16,
        mask32x16,
        u16,
        _mm512_maskz_compress_epi32,
        _mm512_mask_storeu_epi32
    );
    exact_store!(
        compress_store_i64x8,
        i64,
        i64x8,
        mask64x8,
        u8,
        _mm512_maskz_compress_epi64,
        _mm512_mask_storeu_epi64
    );
    exact_store!(
        compress_store_u64x8,
        u64,
        u64x8,
        mask64x8,
        u8,
        _mm512_maskz_compress_epi64,
        _mm512_mask_storeu_epi64
    );
}
