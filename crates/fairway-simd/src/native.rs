use crate::{QwordTable, WordTable, partition::partition_lanes};
use fearless_simd::{i32x4, i32x8, i64x4, mask32x4, mask32x8, mask64x4, prelude::*};

// Keep short 128-bit loads in registers rather than calling memcpy
// with a run-time byte count.
#[inline(always)]
fn prefix<S: Simd, V: SimdBase<S, Element: Default>>(s: S, src: &[V::Element]) -> V {
    if src.len() >= V::LEN {
        return V::from_slice(s, &src[..V::LEN]);
    }
    let mut v = V::splat(s, V::Element::default());
    let dst = v.as_mut_slice();
    match src.len() {
        0 => {}
        1 => dst[0] = src[0],
        2 => dst[..2].copy_from_slice(src),
        3 => dst[..3].copy_from_slice(src),
        4 => dst[..4].copy_from_slice(src),
        5 => dst[..5].copy_from_slice(src),
        6 => dst[..6].copy_from_slice(src),
        7 => dst[..7].copy_from_slice(src),
        n => dst[..n].copy_from_slice(src),
    }
    v
}

/// Native-width operations with portable defaults and backend-specific fast paths.
pub trait Native: Simd {
    /// Read up to one packet of halfwords, zeroing all unused lanes.
    #[inline(always)]
    fn load_u16_prefix(self, src: &[u16]) -> Self::u16s {
        prefix(self, src)
    }

    /// Read up to one packet of words, zeroing all unused lanes.
    #[inline(always)]
    fn load_i32_prefix(self, src: &[i32]) -> Self::i32s {
        prefix(self, src)
    }

    /// Load up to one packet of IEEE binary16 values in lane order, zeroing unused lanes.
    #[inline(always)]
    fn load_f16_pair(self, src: &[u16]) -> (Self::f32s, Self::f32s) {
        let (lo, hi) = self.load_u16_prefix(src).widen();
        (
            crate::widen_f16::<Self, Self::f32s>(lo),
            crate::widen_f16::<Self, Self::f32s>(hi),
        )
    }

    /// Round a single f32 result to binary16, ties to even.
    #[inline(always)]
    fn demote_f16(self, x: f32) -> u16 {
        crate::round_f16::<Self, _>(fearless_simd::f32x4::splat(self, x))[0] as u16
    }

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
    use fearless_simd::{
        Avx2, Avx512, Sse2, Sse4_2, f32x8, f32x16, i16x16, i16x32, i64x8, u16x8, u16x16, u32x8,
        u32x16,
    };

    macro_rules! convert_f16 {
        ($token:ident, $packed:ident, $wide:ident, $convert:ident) => {
            #[inline(always)]
            fn load_f16_pair(self, src: &[u16]) -> (Self::f32s, Self::f32s) {
                fearless_simd::kernel!(
                    #[inline(always)]
                    fn kernel(s: $token, src: &[u16]) -> ($wide<$token>, $wide<$token>) {
                        let n = $packed::<$token>::LEN;
                        // Feed conversions from two independent memory operands.
                        let (lo, hi) = if src.len() >= 2 * n {
                            (
                                $packed::from_slice(s, &src[..n]),
                                $packed::from_slice(s, &src[n..2 * n]),
                            )
                        } else {
                            s.load_u16_prefix(src).split()
                        };
                        (
                            $convert(lo.into()).simd_into(s),
                            $convert(hi.into()).simd_into(s),
                        )
                    }
                );
                kernel(self, src)
            }
            #[inline(always)]
            fn demote_f16(self, x: f32) -> u16 {
                fearless_simd::kernel!(
                    #[inline(always)]
                    fn convert(_s: $token, x: f32) -> u16 {
                        let h = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(x));
                        _mm_cvtsi128_si32(h) as u16
                    }
                );
                convert(self, x)
            }
        };
    }
    impl Native for Sse2 {}
    impl Native for Sse4_2 {}
    impl Native for Avx2 {
        #[inline(always)]
        fn load_u16_prefix(self, src: &[u16]) -> Self::u16s {
            crate::x86::load_u16x16_prefix(self, src)
        }
        #[inline(always)]
        fn load_i32_prefix(self, src: &[i32]) -> Self::i32s {
            crate::x86::load_i32x8_zero(self, src)
        }

        convert_f16!(Avx2, u16x8, f32x8, _mm256_cvtph_ps);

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
        fn load_u16_prefix(self, src: &[u16]) -> Self::u16s {
            crate::x86::load_u16x32_prefix(self, src)
        }
        #[inline(always)]
        fn load_i32_prefix(self, src: &[i32]) -> Self::i32s {
            crate::x86::load_i32x16_prefix(self, src)
        }

        convert_f16!(Avx512, u16x16, f32x16, _mm512_cvtph_ps);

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
    // A selected lane contributes its bit to the low nibble and one
    // to the high nibble. One horizontal sum produces both the four-lane
    // shuffle index and the number of keys to advance.
    #[inline(always)]
    fn partition_code(s: Neon, mask: i32x4<Neon>) -> usize {
        let weights = i32x4::load_array_ref(s, &[17, 18, 20, 24]);
        (mask & weights).reduce_sum() as usize
    }

    impl Native for Neon {
        #[inline(always)]
        fn demote_f16(self, x: f32) -> u16 {
            fearless_simd::kernel!(
                #[inline(always)]
                fn convert(_s: Neon, x: f32) -> u16 {
                    use core::arch::aarch64::*;
                    let h = vcvt_f16_f32(vdupq_n_f32(x));
                    vget_lane_u16::<0>(vreinterpret_u16_f16(h))
                }
            );
            convert(self, x)
        }

        #[inline(always)]
        fn load_f16_pair(self, src: &[u16]) -> (Self::f32s, Self::f32s) {
            use fearless_simd::{f32x4, u16x8};
            fearless_simd::kernel!(
                #[inline(always)]
                fn kernel(s: Neon, bits: u16x8<Neon>) -> (f32x4<Neon>, f32x4<Neon>) {
                    use core::arch::aarch64::*;
                    let h = vreinterpretq_f16_u16(bits.into());
                    (
                        vcvt_f32_f16(vget_low_f16(h)).simd_into(s),
                        vcvt_high_f32_f16(h).simd_into(s),
                    )
                }
            );
            kernel(self, self.load_u16_prefix(src))
        }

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
            let (lo, hi) = mask.to_vector().split();
            let code = partition_code(self, lo.narrow(hi));
            let indices = u8x32::simd_from(self, PARTITION_64[code & 15].0);
            (values.swizzle_dyn(indices), code >> 4)
        }
        #[inline(always)]
        fn partition_i32x4(
            self,
            values: i32x4<Self>,
            mask: mask32x4<Self>,
        ) -> (i32x4<Self>, usize) {
            let code = partition_code(self, mask.to_vector());
            let bits = code & 15;
            // With all high lanes unselected, the first four slots of the
            // eight-lane control partition exactly the four low lanes.
            let control = &PARTITION_32[bits].0[..16];
            let indices = u8x16::from_slice(self, control);
            (values.swizzle_dyn(indices), code >> 4)
        }
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Native for fearless_simd::WasmSimd128 {}

#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
impl Native for fearless_simd::Fallback {}
