// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch;

use fearless_simd::{Avx512, SimdInto, f32x16, u16x32};

/// An AVX-512 token with the additional AVX512BF16 capability.
#[derive(Clone, Copy, Debug)]
pub struct Avx512Bf16(Avx512);

impl Avx512Bf16 {
    /// Prove support for the BF16 dot-product instruction.
    #[inline]
    pub fn new(base: Avx512) -> Option<Self> {
        let supported = std::arch::is_x86_feature_detected!("avx512bf16");
        supported.then_some(Self(base))
    }

    /// Return the underlying AVX-512 token for loads and reductions.
    #[inline(always)]
    pub fn base(self) -> Avx512 {
        self.0
    }

    /// Run a kernel with the additional BF16 feature enabled.
    #[inline]
    pub fn vectorize<R>(self, f: impl FnOnce(Self) -> R) -> R {
        // SAFETY: this token proves AVX-512F and AVX512BF16.
        unsafe { with_bf16(self, f) }
    }

    /// Fused pairwise BF16 products accumulated into f32 with hardware semantics.
    /// Each input lane is the bit pattern of a bfloat16 value.
    #[inline]
    pub fn dot_pairs(
        self,
        acc: f32x16<Avx512>,
        a: u16x32<Avx512>,
        b: u16x32<Avx512>,
    ) -> f32x16<Avx512> {
        // SAFETY: this token proves AVX-512F and AVX512BF16.
        unsafe { dot_pairs(self.0, acc, a, b) }
    }
}

// Match the base AVX-512 kernel context, so loads, adds and reductions
// from that backend can inline into the BF16-specialized caller.
macro_rules! bf16_target {
    ($($kernel:item)*) => {
        $(
            #[target_feature(enable = "fxsr,adx,aes,avx512bf16,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves")]
            #[inline]
            $kernel
        )*
    };
}

bf16_target! {
unsafe fn with_bf16<R, F: FnOnce(Avx512Bf16) -> R>(simd: Avx512Bf16, f: F) -> R {
    f(simd)
}

unsafe fn dot_pairs(
    base: Avx512,
    acc: f32x16<Avx512>,
    a: u16x32<Avx512>,
    b: u16x32<Avx512>,
) -> f32x16<Avx512> {
    let a: arch::__m512i = a.into();
    let b: arch::__m512i = b.into();
    // SAFETY: these vectors have the same size and each bit pattern is valid.
    let a = unsafe { core::mem::transmute::<arch::__m512i, arch::__m512bh>(a) };
    // SAFETY: same representation as the first operand.
    let b = unsafe { core::mem::transmute::<arch::__m512i, arch::__m512bh>(b) };
    arch::_mm512_dpbf16_ps(acc.into(), a, b).simd_into(base)
}
}
