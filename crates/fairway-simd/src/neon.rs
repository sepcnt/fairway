// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Three-channel byte interleaving complements fearless_simd's four-channel operations.
use core::arch::aarch64::{uint8x16x3_t, vld3q_u8, vst3q_u8};
use fearless_simd::{Neon, SimdInto, u8x16};

fearless_simd::kernel!(
    /// Deinterleave sixteen triples into three byte vectors.
    #[inline(always)]
    pub fn load_three(s: Neon, src: &[u8; 48]) -> [u8x16<Neon>; 3] {
        // SAFETY: vld3q_u8 reads exactly the 48 bytes in the array.
        let v = unsafe { vld3q_u8(src.as_ptr()) };
        [v.0.simd_into(s), v.1.simd_into(s), v.2.simd_into(s)]
    }
);

fearless_simd::kernel!(
    /// Interleave three byte vectors into sixteen triples.
    #[inline(always)]
    pub fn store_three(_s: Neon, v: [u8x16<Neon>; 3], dst: &mut [u8; 48]) {
        let v = uint8x16x3_t(v[0].into(), v[1].into(), v[2].into());
        // SAFETY: vst3q_u8 writes exactly the 48 bytes in the exclusive array.
        unsafe { vst3q_u8(dst.as_mut_ptr(), v) }
    }
);

fearless_simd::kernel!(
    /// Shift the high bytes left by N, taking the low N bits from lo.
    #[inline(always)]
    pub fn insert_left<const N: i32>(s: Neon, lo: u8x16<Neon>, hi: u8x16<Neon>) -> u8x16<Neon> {
        core::arch::aarch64::vsliq_n_u8::<N>(lo.into(), hi.into()).simd_into(s)
    }
);
