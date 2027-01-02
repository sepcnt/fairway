// SPDX-License-Identifier: Apache-2.0 OR MIT

//! NEON operations complementing fearless_simd.
use core::arch::aarch64::{uint8x16x3_t, vld3q_u8, vst3q_u8};
use fearless_simd::{Neon, SimdInto, u8x16};

/// Wrapping dot product of paired packets, or `None` on cores without UDOT.
#[inline]
pub fn dot_bytes(s: Neon, a: &[[u8; 16]], b: &[[u8; 16]]) -> Option<u32> {
    #[target_feature(enable = "neon,dotprod")]
    fn dot(s: Neon, a: &[[u8; 16]], b: &[[u8; 16]]) -> u32 {
        use core::arch::aarch64::{vaddvq_u32, vdotq_u32, vdupq_n_u32};
        use fearless_simd::SimdBase;

        let mut sum = vdupq_n_u32(0);
        for (x, y) in a.iter().zip(b) {
            let x = u8x16::load_array_ref(s, x);
            let y = u8x16::load_array_ref(s, y);
            sum = vdotq_u32(sum, x.into(), y.into());
        }
        vaddvq_u32(sum)
    }

    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the token proves NEON; the feature test proves UDOT.
        Some(unsafe { dot(s, a, b) })
    } else {
        None
    }
}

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
