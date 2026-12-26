use crate::{QwordTable, WordTable, partition::partition_lanes};
use fearless_simd::{i32x4, i32x8, i64x4, mask32x4, mask32x8, mask64x4, prelude::*};

/// Native-width operations with portable defaults and backend-specific fast paths.
pub trait Native: Simd {
    /// Add signed products to a wrapping horizontal sum. Only the total
    /// across both accumulators is specified, not the grouping of lanes.
    #[inline(always)]
    fn accumulate_i16_products(self, sum: &mut [Self::i32s; 2], a: Self::i16s, b: Self::i16s) {
        sum[0] += a.pairwise_dot_product(b);
    }

    #[inline(always)]
    fn mul_high_i16s(self, a: Self::i16s, b: Self::i16s) -> Self::i16s {
        let (lo, hi) = a.widening_mul(b);
        (lo >> 16).narrow(hi >> 16)
    }
    /// Load words with indices wrapped to the power-of-two table extent.
    #[inline(always)]
    fn gather_word_table(self, table: WordTable<'_>, index: Self::u32s) -> Self::u32s {
        Self::u32s::from_fn(self, |lane| table.word(index[lane]))
    }
    #[inline(always)]
    fn gather_qword_table(self, table: QwordTable<'_>, index: Self::i64s) -> Self::i64s {
        Self::i64s::from_fn(self, |lane| table.word(index[lane]))
    }
    #[inline(always)]
    fn permute_qwords(self, values: Self::i64s, index: Self::i64s) -> Self::i64s {
        let values = values.as_slice();
        Self::i64s::from_fn(self, |lane| {
            values[index[lane] as usize & (values.len() - 1)]
        })
    }
    #[inline(always)]
    fn permute_words(self, values: Self::u32s, index: Self::u32s) -> Self::u32s {
        let values = values.as_slice();
        Self::u32s::from_fn(self, |lane| {
            values[index[lane] as usize & (values.len() - 1)]
        })
    }
    #[inline(always)]
    fn partition_i32x4(self, v: i32x4<Self>, m: mask32x4<Self>) -> (i32x4<Self>, usize) {
        partition_lanes::<Self, _>(v, m.to_bitmask())
    }
    #[inline(always)]
    fn partition_i32x8(self, v: i32x8<Self>, m: mask32x8<Self>) -> (i32x8<Self>, usize) {
        partition_lanes::<Self, _>(v, m.to_bitmask())
    }
    #[inline(always)]
    fn partition_i64x4(self, v: i64x4<Self>, m: mask64x4<Self>) -> (i64x4<Self>, usize) {
        partition_lanes::<Self, _>(v, m.to_bitmask())
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::*;
    use crate::{partition::*, x86::arch::*};
    use fearless_simd::{Avx2, Avx512, Sse2, Sse4_2, i16x16, i16x32, i64x8, u32x8, u32x16};
    impl Native for Sse2 {}
    impl Native for Sse4_2 {}
    impl Native for Avx2 {
        #[inline(always)]
        fn mul_high_i16s(self, a: Self::i16s, b: Self::i16s) -> Self::i16s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(token: Avx2, a: i16x16<Avx2>, b: i16x16<Avx2>) -> i16x16<Avx2> {
                    _mm256_mulhi_epi16(a.into(), b.into()).simd_into(token)
                }
            );
            kernel(self, a, b)
        }
        #[inline(always)]
        fn gather_word_table(self, table: WordTable<'_>, index: Self::u32s) -> Self::u32s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(token: Avx2, table: WordTable<'_>, index: u32x8<Avx2>) -> u32x8<Avx2> {
                    let index = index & table.mask;
                    // SAFETY: the mask limits indices to this borrowed word slice
                    // and to the nonnegative signed i32 gather-index range.
                    unsafe {
                        _mm256_i32gather_epi32::<4>(table.words.as_ptr().cast(), index.into())
                    }
                    .simd_into(token)
                }
            );
            kernel(self, table, index)
        }
        #[inline(always)]
        fn gather_qword_table(self, table: QwordTable<'_>, index: Self::i64s) -> Self::i64s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(token: Avx2, table: QwordTable<'_>, index: i64x4<Avx2>) -> i64x4<Avx2> {
                    let index = index & table.mask;
                    // SAFETY: wrapping the lanes to the validated slice extent
                    // makes each indexed 8-byte load valid.
                    unsafe {
                        _mm256_i64gather_epi64::<8>(table.words.as_ptr().cast(), index.into())
                    }
                    .simd_into(token)
                }
            );
            kernel(self, table, index)
        }
        #[inline(always)]
        fn permute_qwords(self, values: Self::i64s, index: Self::i64s) -> Self::i64s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(token: Avx2, values: i64x4<Avx2>, index: i64x4<Avx2>) -> i64x4<Avx2> {
                    let doubled = _mm256_slli_epi64::<1>(index.into());
                    let pair = _mm256_shuffle_epi32::<0xa0>(doubled);
                    let high_halves = _mm256_set_epi32(1, 0, 1, 0, 1, 0, 1, 0);
                    let index = _mm256_or_si256(pair, high_halves);
                    _mm256_permutevar8x32_epi32(values.into(), index).simd_into(token)
                }
            );
            kernel(self, values, index)
        }
        #[inline(always)]
        fn permute_words(self, values: Self::u32s, index: Self::u32s) -> Self::u32s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(token: Avx2, values: u32x8<Avx2>, index: u32x8<Avx2>) -> u32x8<Avx2> {
                    _mm256_permutevar8x32_epi32(values.into(), index.into()).simd_into(token)
                }
            );
            kernel(self, values, index)
        }
        #[inline(always)]
        fn partition_i32x8(
            self,
            values: i32x8<Self>,
            mask: mask32x8<Self>,
        ) -> (i32x8<Self>, usize) {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(
                    token: Avx2,
                    values: i32x8<Avx2>,
                    mask: mask32x8<Avx2>,
                ) -> (i32x8<Avx2>, usize) {
                    let bits = token.to_bitmask_mask32x8(mask) as usize & 255;
                    let control = i32x8::load_array_ref(token, &PARTITION_32[bits].0).into();
                    let result = _mm256_permutevar8x32_epi32(values.into(), control);
                    (result.simd_into(token), bits.count_ones() as usize)
                }
            );
            kernel(self, values, mask)
        }
        #[inline(always)]
        fn partition_i64x4(
            self,
            values: i64x4<Self>,
            mask: mask64x4<Self>,
        ) -> (i64x4<Self>, usize) {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(
                    token: Avx2,
                    values: i64x4<Avx2>,
                    mask: mask64x4<Avx2>,
                ) -> (i64x4<Avx2>, usize) {
                    let bits = token.to_bitmask_mask64x4(mask) as usize & 15;
                    let control = i32x8::load_array_ref(token, &PARTITION_64[bits].0).into();
                    let result = _mm256_permutevar8x32_epi32(values.into(), control);
                    (result.simd_into(token), bits.count_ones() as usize)
                }
            );
            kernel(self, values, mask)
        }
    }
    impl Native for Avx512 {
        #[inline(always)]
        fn mul_high_i16s(self, a: Self::i16s, b: Self::i16s) -> Self::i16s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(token: Avx512, a: i16x32<Avx512>, b: i16x32<Avx512>) -> i16x32<Avx512> {
                    _mm512_mulhi_epi16(a.into(), b.into()).simd_into(token)
                }
            );
            kernel(self, a, b)
        }
        #[inline(always)]
        fn gather_word_table(self, table: WordTable<'_>, index: Self::u32s) -> Self::u32s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(
                    token: Avx512,
                    table: WordTable<'_>,
                    index: u32x16<Avx512>,
                ) -> u32x16<Avx512> {
                    let index = index & table.mask;
                    // SAFETY: the mask limits indices to this borrowed word slice
                    // and to the nonnegative signed i32 gather-index range.
                    unsafe {
                        _mm512_i32gather_epi32::<4>(index.into(), table.words.as_ptr().cast())
                    }
                    .simd_into(token)
                }
            );
            kernel(self, table, index)
        }
        #[inline(always)]
        fn gather_qword_table(self, table: QwordTable<'_>, index: Self::i64s) -> Self::i64s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(
                    token: Avx512,
                    table: QwordTable<'_>,
                    index: i64x8<Avx512>,
                ) -> i64x8<Avx512> {
                    let index = index & table.mask;
                    // SAFETY: wrapping the lanes to the validated slice extent
                    // makes each indexed 8-byte load valid.
                    unsafe {
                        _mm512_i64gather_epi64::<8>(index.into(), table.words.as_ptr().cast())
                    }
                    .simd_into(token)
                }
            );
            kernel(self, table, index)
        }
        #[inline(always)]
        fn permute_qwords(self, values: Self::i64s, index: Self::i64s) -> Self::i64s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(
                    token: Avx512,
                    values: i64x8<Avx512>,
                    index: i64x8<Avx512>,
                ) -> i64x8<Avx512> {
                    _mm512_permutexvar_epi64(index.into(), values.into()).simd_into(token)
                }
            );
            kernel(self, values, index)
        }
        #[inline(always)]
        fn permute_words(self, values: Self::u32s, index: Self::u32s) -> Self::u32s {
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(
                    token: Avx512,
                    values: u32x16<Avx512>,
                    index: u32x16<Avx512>,
                ) -> u32x16<Avx512> {
                    _mm512_permutexvar_epi32(index.into(), values.into()).simd_into(token)
                }
            );
            kernel(self, values, index)
        }
    }
}
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use crate::partition::*;
    use fearless_simd::{Neon, u8x16, u8x32};
    impl Native for Neon {
        #[inline(always)]
        fn accumulate_i16_products(self, sum: &mut [Self::i32s; 2], a: Self::i16s, b: Self::i16s) {
            // Accumulate both halves independently via SMLAL and SMLAL2.
            let (lo, hi) = a.widening_mul(b);
            sum[0] += lo;
            sum[1] += hi;
        }

        #[inline(always)]
        fn partition_i32x8(
            self,
            values: i32x8<Self>,
            mask: mask32x8<Self>,
        ) -> (i32x8<Self>, usize) {
            let bits = mask.to_bitmask() as usize & 255;
            let indices = u8x32::simd_from(self, PARTITION_32[bits].0);
            (values.swizzle_dyn(indices), bits.count_ones() as usize)
        }
        #[inline(always)]
        fn partition_i64x4(
            self,
            values: i64x4<Self>,
            mask: mask64x4<Self>,
        ) -> (i64x4<Self>, usize) {
            let bits = mask.to_bitmask() as usize & 15;
            let indices = u8x32::simd_from(self, PARTITION_64[bits].0);
            (values.swizzle_dyn(indices), bits.count_ones() as usize)
        }
        #[inline(always)]
        fn partition_i32x4(
            self,
            values: i32x4<Self>,
            mask: mask32x4<Self>,
        ) -> (i32x4<Self>, usize) {
            let bits = mask.to_bitmask() as usize & 15;
            // With all high lanes unselected, the first four slots of the
            // eight-lane control partition exactly the four low lanes.
            let control = &PARTITION_32[bits].0[..16];
            let indices = u8x16::from_slice(self, control);
            (values.swizzle_dyn(indices), bits.count_ones() as usize)
        }
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Native for fearless_simd::WasmSimd128 {}
