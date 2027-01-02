// SPDX-License-Identifier: Apache-2.0 OR MIT

use core::arch::{
    aarch64::{float32x4_t, uint16x8_t},
    asm,
};

use fearless_simd::{Neon, SimdInto, f32x4, u16x8};

/// A NEON token with the additional AArch64 BF16 capability.
#[derive(Clone, Copy, Debug)]
pub struct NeonBf16(Neon);

impl NeonBf16 {
    /// Prove support for the BF16 dot-product instruction.
    #[inline]
    pub fn new(base: Neon) -> Option<Self> {
        let supported = std::arch::is_aarch64_feature_detected!("bf16");
        supported.then_some(Self(base))
    }

    /// Return the underlying NEON token for loads and reductions.
    #[inline(always)]
    pub fn base(self) -> Neon {
        self.0
    }

    /// Run a kernel with the additional BF16 feature enabled.
    #[inline]
    pub fn vectorize<R>(self, f: impl FnOnce(Self) -> R) -> R {
        // SAFETY: this token proves NEON and BF16.
        unsafe { with_bf16(self, f) }
    }

    /// Accumulate adjacent pairs of BF16 products using BFDOT semantics.
    /// The input u16 lanes contain the unchanged bits of bfloat16 values.
    #[inline]
    pub fn dot_pairs(self, acc: f32x4<Neon>, a: u16x8<Neon>, b: u16x8<Neon>) -> f32x4<Neon> {
        // SAFETY: this token proves NEON and BF16.
        unsafe { dot_pairs(self.0, acc, a, b) }
    }
}

#[target_feature(enable = "neon,bf16")]
#[inline]
fn with_bf16<R>(token: NeonBf16, f: impl FnOnce(NeonBf16) -> R) -> R {
    f(token)
}

#[target_feature(enable = "neon,bf16")]
#[inline]
fn dot_pairs(base: Neon, acc: f32x4<Neon>, a: u16x8<Neon>, b: u16x8<Neon>) -> f32x4<Neon> {
    let mut acc: float32x4_t = acc.into();
    let a: uint16x8_t = a.into();
    let b: uint16x8_t = b.into();
    // SAFETY: the target has BF16 and NEON. The three operands are full
    // 128-bit vectors; only the accumulator is written and no memory is used.
    // Stable stdarch does not currently expose the AArch64 BF16 instruction.
    unsafe {
        asm!(
            "bfdot {acc:v}.4s, {a:v}.8h, {b:v}.8h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nomem, nostack, preserves_flags),
        );
    }
    acc.simd_into(base)
}
