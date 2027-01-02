// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch;

use fearless_simd::{
    Avx512, ExtractToken, SimdBase, SimdInto, SimdMask, f32x4, f32x8, f32x16, f64x2, f64x4, f64x8,
};

/// AVX-512 floating-point exponent scaling.
pub trait Avx512Scale: SimdBase<Avx512> {
    /// Multiply by two to the power of the floor of each exponent lane.
    ///
    /// This uses the hardware SCALEF instruction, including IEEE overflow
    /// and subnormal rounding for finite inputs.
    fn mul_by_floor_pow2(self, exponent: Self) -> Self;

    /// Scale active lanes and return positive zero in inactive lanes.
    fn mul_by_floor_pow2_or_zero(self, exponent: Self, active: Self::Mask) -> Self;
}

macro_rules! scalef {
    ($(($v:ident, $op:ident, $masked:ident)),+ $(,)?) => {
        $(
            impl Avx512Scale for $v<Avx512> {
                #[inline(always)]
                fn mul_by_floor_pow2(self, exponent: Self) -> Self {
                    fearless_simd::kernel!(
                        #[inline(always)]
                        fn scale(s: Avx512, x: $v<Avx512>, e: $v<Avx512>) -> $v<Avx512> {
                            arch::$op(x.into(), e.into()).simd_into(s)
                        }
                    );
                    scale(self.token(), self, exponent)
                }

                #[inline(always)]
                fn mul_by_floor_pow2_or_zero(self, exponent: Self, active: Self::Mask) -> Self {
                    fearless_simd::kernel!(
                        #[inline(always)]
                        fn scale(s: Avx512, x: $v<Avx512>, e: $v<Avx512>, mask: u64) -> $v<Avx512> {
                            arch::$masked(mask as _, x.into(), e.into()).simd_into(s)
                        }
                    );
                    scale(self.token(), self, exponent, active.to_bitmask())
                }
            }
        )+
    };
}

scalef! {
    (f32x4, _mm_scalef_ps, _mm_maskz_scalef_ps),
    (f32x8, _mm256_scalef_ps, _mm256_maskz_scalef_ps),
    (f32x16, _mm512_scalef_ps, _mm512_maskz_scalef_ps),
    (f64x2, _mm_scalef_pd, _mm_maskz_scalef_pd),
    (f64x4, _mm256_scalef_pd, _mm256_maskz_scalef_pd),
    (f64x8, _mm512_scalef_pd, _mm512_maskz_scalef_pd),
}
