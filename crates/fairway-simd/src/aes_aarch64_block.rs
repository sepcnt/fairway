// SPDX-License-Identifier: Apache-2.0 OR MIT

use core::arch::aarch64 as arch;

use crate::Aes;

/// A 128-bit AES state. Copying its byte representation does not require AES.
#[derive(Clone, Copy)]
#[allow(missing_debug_implementations)] // AES state can contain key material.
pub struct AesBlock(arch::uint8x16_t);

impl AesBlock {
    /// Copy all 16 bytes into the AES state.
    #[inline(always)]
    pub fn load(bytes: &[u8; 16]) -> Self {
        // SAFETY: on little-endian AArch64 the representations have equal
        // size and byte order. Every bit pattern is valid.
        Self(unsafe { core::mem::transmute::<[u8; 16], arch::uint8x16_t>(*bytes) })
    }

    /// Copy all bytes out of the AES state.
    #[inline(always)]
    pub fn bytes(self) -> [u8; 16] {
        // SAFETY: this is the inverse representation conversion of load.
        unsafe { core::mem::transmute::<arch::uint8x16_t, [u8; 16]>(self.0) }
    }
}

impl Aes {
    /// Run the closure with the AArch64 AES feature enabled.
    #[inline]
    pub fn vectorize<R>(self, f: impl FnOnce(Self) -> R) -> R {
        // SAFETY: the token proves both NEON and AES support.
        unsafe { with_aes(self, f) }
    }

    /// XOR two states without a substitution round.
    #[inline]
    pub fn xor(self, a: AesBlock, b: AesBlock) -> AesBlock {
        // SAFETY: the token proves NEON support.
        unsafe { xor(a, b) }
    }

    /// Apply a full encryption round, with the round key XORed last.
    #[inline]
    pub fn round(self, block: AesBlock, key: AesBlock) -> AesBlock {
        // SAFETY: the token proves both NEON and AES support.
        unsafe { round(block, key) }
    }

    /// Apply the final encryption round, omitting MixColumns.
    #[inline]
    pub fn last(self, block: AesBlock, key: AesBlock) -> AesBlock {
        // SAFETY: the token proves both NEON and AES support.
        unsafe { last(block, key) }
    }
}

#[target_feature(enable = "aes,neon")]
#[inline]
fn with_aes<R>(token: Aes, f: impl FnOnce(Aes) -> R) -> R {
    f(token)
}

#[target_feature(enable = "neon")]
#[inline]
fn xor(a: AesBlock, b: AesBlock) -> AesBlock {
    AesBlock(arch::veorq_u8(a.0, b.0))
}

#[target_feature(enable = "aes,neon")]
#[inline]
fn round(block: AesBlock, key: AesBlock) -> AesBlock {
    // AESE applies its key before substitution. Use zero there to match
    // the full-round interface's independent post-mixing key XOR.
    AesBlock(arch::veorq_u8(
        arch::vaesmcq_u8(arch::vaeseq_u8(block.0, arch::vdupq_n_u8(0))),
        key.0,
    ))
}

#[target_feature(enable = "aes,neon")]
#[inline]
fn last(block: AesBlock, key: AesBlock) -> AesBlock {
    AesBlock(arch::veorq_u8(
        arch::vaeseq_u8(block.0, arch::vdupq_n_u8(0)),
        key.0,
    ))
}
