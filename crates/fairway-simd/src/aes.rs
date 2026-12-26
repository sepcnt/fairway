// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

/// Proof that hardware AES is available, independent of the SIMD tier.
#[derive(Clone, Copy, Debug)]
pub struct Aes(());

// The fearless AVX-512 tier includes both AES and SSE2.
impl From<fearless_simd::Avx512> for Aes {
    #[inline]
    fn from(_: fearless_simd::Avx512) -> Self {
        Self(())
    }
}

impl Aes {
    /// Detect AES support.
    #[inline]
    pub fn detect() -> Option<Self> {
        let supported = std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("sse2");
        supported.then_some(Self(()))
    }

    /// XOR the first key, then apply one full AES round per remaining key.
    /// Return the low word without storing the unused upper half.
    /// An empty key schedule returns the input's low word.
    #[inline]
    pub fn full_rounds_low<const N: usize>(self, input: [u64; 2], keys: &[[u8; 16]; N]) -> u64 {
        // SAFETY: the token proves AES and SSE2.
        unsafe { full_rounds_low(input, keys) }
    }
}

#[target_feature(enable = "aes,sse2")]
#[inline]
unsafe fn full_rounds_low<const N: usize>([lo, hi]: [u64; 2], keys: &[[u8; 16]; N]) -> u64 {
    let Some((first, rounds)) = keys.split_first() else {
        return lo;
    };
    #[cfg(target_arch = "x86_64")]
    let block = arch::_mm_set_epi64x(hi as i64, lo as i64);
    #[cfg(target_arch = "x86")]
    let block = arch::_mm_set_epi32((hi >> 32) as i32, hi as i32, (lo >> 32) as i32, lo as i32);
    // SAFETY: each borrowed key is a complete 16-byte array; the loads are unaligned.
    let load = |key: &[u8; 16]| unsafe { arch::_mm_loadu_si128(key.as_ptr().cast()) };
    let mut state = arch::_mm_xor_si128(block, load(first));
    for key in rounds {
        state = arch::_mm_aesenc_si128(state, load(key));
    }
    #[cfg(target_arch = "x86_64")]
    {
        arch::_mm_cvtsi128_si64(state) as u64
    }
    #[cfg(target_arch = "x86")]
    {
        let mut out = 0_u64;
        // SAFETY: the destination holds the eight bytes that this instruction writes.
        unsafe { arch::_mm_storel_epi64(core::ptr::from_mut(&mut out).cast(), state) };
        out
    }
}

/// A 128-bit AES state. Loading and extracting a state do not require AES.
#[derive(Clone, Copy)]
#[allow(missing_debug_implementations)] // AES state can contain key material.
pub struct AesBlock(arch::__m128i);

impl AesBlock {
    /// Copy all 16 bytes from a block into the AES state.
    #[inline(always)]
    pub fn load(bytes: &[u8; 16]) -> Self {
        // SAFETY: both representations are 16 bytes and accept all bit patterns.
        Self(unsafe { core::mem::transmute::<[u8; 16], arch::__m128i>(*bytes) })
    }

    /// Extract all 16 bytes of the state.
    #[inline(always)]
    pub fn bytes(self) -> [u8; 16] {
        // SAFETY: both representations are 16 bytes and accept all bit patterns.
        unsafe { core::mem::transmute::<arch::__m128i, [u8; 16]>(self.0) }
    }
}

impl Aes {
    /// Run the closure in a target context where round operations can inline.
    #[inline]
    pub fn vectorize<R>(self, f: impl FnOnce(Self) -> R) -> R {
        let avx = std::arch::is_x86_feature_detected!("avx");
        // SAFETY: the token proves SSE2 and AES; the wider context also
        // requires AVX to be available to this process.
        unsafe {
            if avx {
                with_aes_avx(self, f)
            } else {
                with_aes(self, f)
            }
        }
    }

    /// XOR two states without a substitution round.
    #[inline(always)]
    pub fn xor(self, a: AesBlock, b: AesBlock) -> AesBlock {
        // SAFETY: this token proves SSE2.
        unsafe { xor(a, b) }
    }

    /// Apply one AES encryption round including MixColumns.
    #[inline(always)]
    pub fn round(self, block: AesBlock, key: AesBlock) -> AesBlock {
        // SAFETY: this token proves SSE2 and AES.
        unsafe { round(block, key) }
    }

    /// Apply the final encryption round, omitting MixColumns.
    #[inline(always)]
    pub fn last(self, block: AesBlock, key: AesBlock) -> AesBlock {
        // SAFETY: this token proves SSE2 and AES.
        unsafe { last(block, key) }
    }
}

#[target_feature(enable = "aes,sse2")]
#[inline]
unsafe fn with_aes<R>(aes: Aes, f: impl FnOnce(Aes) -> R) -> R {
    f(aes)
}

#[target_feature(enable = "aes,avx,sse2")]
#[inline]
unsafe fn with_aes_avx<R>(aes: Aes, f: impl FnOnce(Aes) -> R) -> R {
    f(aes)
}

#[target_feature(enable = "sse2")]
#[inline]
unsafe fn xor(a: AesBlock, b: AesBlock) -> AesBlock {
    AesBlock(arch::_mm_xor_si128(a.0, b.0))
}

#[target_feature(enable = "aes,sse2")]
#[inline]
unsafe fn round(block: AesBlock, key: AesBlock) -> AesBlock {
    AesBlock(arch::_mm_aesenc_si128(block.0, key.0))
}

#[target_feature(enable = "aes,sse2")]
#[inline]
unsafe fn last(block: AesBlock, key: AesBlock) -> AesBlock {
    AesBlock(arch::_mm_aesenclast_si128(block.0, key.0))
}

/// Proof that the CPU and OS can execute 256-bit AES on two independent blocks.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub struct AesPair(());

/// Two independent 128-bit AES states in one register.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[allow(missing_debug_implementations)] // AES state can contain key material.
pub struct AesPairBlock(arch::__m256i);

#[cfg(target_arch = "x86_64")]
impl AesPairBlock {
    /// Copy both adjacent AES blocks into the pair.
    #[inline(always)]
    pub fn load(bytes: &[u8; 32]) -> Self {
        // SAFETY: both representations are 32 bytes and accept all bit patterns.
        Self(unsafe { core::mem::transmute::<[u8; 32], arch::__m256i>(*bytes) })
    }

    /// Combine two separately stored blocks, low lane first.
    #[inline(always)]
    pub fn from_halves(lo: &[u8; 16], hi: &[u8; 16]) -> Self {
        // SAFETY: the two contiguous arrays and the register are both 32 bytes.
        Self(unsafe { core::mem::transmute::<[[u8; 16]; 2], arch::__m256i>([*lo, *hi]) })
    }

    /// Extract both blocks in the same order as [`Self::from_halves`].
    #[inline(always)]
    pub fn halves(self) -> [[u8; 16]; 2] {
        // SAFETY: both representations are 32 bytes and permit any bit pattern.
        unsafe { core::mem::transmute::<arch::__m256i, [[u8; 16]; 2]>(self.0) }
    }
}

// The fearless AVX-512 tier includes AVX2, VAES and AES, the same
// three features required by AesPair::detect.
#[cfg(target_arch = "x86_64")]
impl From<fearless_simd::Avx512> for AesPair {
    #[inline]
    fn from(_: fearless_simd::Avx512) -> Self {
        Self(())
    }
}

#[cfg(target_arch = "x86_64")]
impl AesPair {
    /// Detect support, including AES for single-block finalization.
    #[inline]
    pub fn detect() -> Option<Self> {
        let supported = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("aes");
        supported.then_some(Self(()))
    }

    /// Run a closure in a context where the pair operations can inline.
    #[inline]
    pub fn vectorize<R>(self, f: impl FnOnce(Self) -> R) -> R {
        // SAFETY: the token proves AVX2, VAES and AES.
        unsafe { with_aes_pair(self, f) }
    }

    /// XOR the corresponding lanes.
    #[inline(always)]
    pub fn xor(self, a: AesPairBlock, b: AesPairBlock) -> AesPairBlock {
        // SAFETY: the token proves AVX2.
        unsafe { pair_xor(a, b) }
    }

    /// Apply an independent full AES encryption round to each block.
    #[inline(always)]
    pub fn round(self, a: AesPairBlock, key: AesPairBlock) -> AesPairBlock {
        // SAFETY: the token proves AVX2 and VAES.
        unsafe { pair_round(a, key) }
    }

    /// XOR the two lanes into one AES block.
    #[inline(always)]
    pub fn collapse(self, block: AesPairBlock) -> AesBlock {
        // SAFETY: the token proves AVX2.
        unsafe { pair_collapse(block) }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes,aes")]
#[inline]
unsafe fn with_aes_pair<R>(pair: AesPair, f: impl FnOnce(AesPair) -> R) -> R {
    f(pair)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pair_xor(a: AesPairBlock, b: AesPairBlock) -> AesPairBlock {
    AesPairBlock(arch::_mm256_xor_si256(a.0, b.0))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,vaes")]
#[inline]
unsafe fn pair_round(a: AesPairBlock, key: AesPairBlock) -> AesPairBlock {
    AesPairBlock(arch::_mm256_aesenc_epi128(a.0, key.0))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pair_collapse(block: AesPairBlock) -> AesBlock {
    AesBlock(arch::_mm_xor_si128(
        arch::_mm256_castsi256_si128(block.0),
        arch::_mm256_extracti128_si256::<1>(block.0),
    ))
}
