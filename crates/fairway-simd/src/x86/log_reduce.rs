// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch;

use fearless_simd::{Avx512, ExtractToken, SimdInto, f32x4, f32x8, f32x16, f64x2, f64x4, f64x8};

/// Native AVX-512 mantissa and exponent extraction for logarithms.
pub trait Avx512LogReduce: Copy {
    /// Split positive finite lanes as x = mantissa × 2^exponent, with
    /// mantissa in [0.75, 1.5). Hardware also normalizes subnormals.
    fn log_reduce(self) -> (Self, Self);
}

macro_rules! reduce {
    ($(($v:ident, $r:ident, $mant:ident, $exp:ident, $sub:ident)),+ $(,)?) => {
        $(
            impl Avx512LogReduce for $v<Avx512> {
                #[inline(always)]
                fn log_reduce(self) -> (Self, Self) {
                    fearless_simd::kernel!(
                        #[inline(always)]
                        fn reduce(s: Avx512, x: $v<Avx512>) -> ($v<Avx512>, $v<Avx512>) {
                            let x: arch::$r = x.into();
                            let y = arch::$mant::<{arch::_MM_MANT_NORM_P75_1P5}, {arch::_MM_MANT_SIGN_ZERO}>(x);
                            let e = arch::$sub(arch::$exp(x), arch::$exp(y));
                            (y.simd_into(s), e.simd_into(s))
                        }
                    );
                    reduce(self.token(), self)
                }
            }
        )+
    }
}

reduce! {
    (f32x4, __m128, _mm_getmant_ps, _mm_getexp_ps, _mm_sub_ps),
    (f32x8, __m256, _mm256_getmant_ps, _mm256_getexp_ps, _mm256_sub_ps),
    (f32x16, __m512, _mm512_getmant_ps, _mm512_getexp_ps, _mm512_sub_ps),
    (f64x2, __m128d, _mm_getmant_pd, _mm_getexp_pd, _mm_sub_pd),
    (f64x4, __m256d, _mm256_getmant_pd, _mm256_getexp_pd, _mm256_sub_pd),
    (f64x8, __m512d, _mm512_getmant_pd, _mm512_getexp_pd, _mm512_sub_pd),
}
