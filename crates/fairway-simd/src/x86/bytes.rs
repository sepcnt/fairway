// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch;
use fearless_simd::{Avx2, Avx512, SimdInto, i8x32, i8x64, i16x16, i16x32, u8x32, u8x64};

fearless_simd::kernel!(
    /// Sum adjacent unsigned × signed byte products, saturating each pair to i16.
    #[inline(always)]
    pub fn maddubs_32(s: Avx2, a: u8x32<Avx2>, b: i8x32<Avx2>) -> i16x16<Avx2> {
        arch::_mm256_maddubs_epi16(a.into(), b.into()).simd_into(s)
    }
);

fearless_simd::kernel!(
    /// Sum adjacent unsigned × signed byte products, saturating each pair to i16.
    #[inline(always)]
    pub fn maddubs_64(s: Avx512, a: u8x64<Avx512>, b: i8x64<Avx512>) -> i16x32<Avx512> {
        arch::_mm512_maddubs_epi16(a.into(), b.into()).simd_into(s)
    }
);
