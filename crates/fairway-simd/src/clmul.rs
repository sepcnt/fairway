// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64 as arch;
#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

/// Proof of native carry-less multiply support, independent of the SIMD tier.
#[derive(Clone, Copy, Debug)]
pub struct ClMul(());

impl ClMul {
    /// Detect native carry-less multiplication for 128-bit blocks.
    #[inline]
    pub fn detect() -> Option<Self> {
        #[cfg(not(target_arch = "aarch64"))]
        let supported = std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse2");
        // Rust groups PMULL under the AES target feature. Check PMULL
        // separately so AES alone is not used as proof for the instruction.
        #[cfg(target_arch = "aarch64")]
        let supported = std::arch::is_aarch64_feature_detected!("aes")
            && std::arch::is_aarch64_feature_detected!("pmull")
            && std::arch::is_aarch64_feature_detected!("neon");
        supported.then_some(Self(()))
    }

    /// For each block, XOR it with the two corresponding lane products.
    #[inline]
    pub fn fold(self, initial: [u8; 16], key: [u64; 2], blocks: &[[u8; 16]]) -> [u8; 16] {
        // SAFETY: detect proves the backend's required features.
        unsafe { fold(initial, key, blocks) }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "pclmulqdq,sse2")]
fn fold(initial: [u8; 16], key: [u64; 2], blocks: &[[u8; 16]]) -> [u8; 16] {
    let load = |block: &[u8; 16]| {
        // SAFETY: a block contains all 16 bytes; the load is unaligned.
        unsafe { arch::_mm_loadu_si128(block.as_ptr().cast()) }
    };
    // SAFETY: the key holds exactly 16 bytes; the load is unaligned.
    let key = unsafe { arch::_mm_loadu_si128(key.as_ptr().cast()) };
    let mut acc = load(&initial);
    for block in blocks {
        let lo = arch::_mm_clmulepi64_si128::<0x00>(acc, key);
        let hi = arch::_mm_clmulepi64_si128::<0x11>(acc, key);
        acc = arch::_mm_xor_si128(arch::_mm_xor_si128(lo, hi), load(block));
    }
    let mut result = [0; 16];
    // SAFETY: the result holds all 16 bytes; the store is unaligned.
    unsafe { arch::_mm_storeu_si128(result.as_mut_ptr().cast(), acc) };
    result
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes,neon")]
fn fold(initial: [u8; 16], key: [u64; 2], blocks: &[[u8; 16]]) -> [u8; 16] {
    let load = |block: &[u8; 16]| {
        // SAFETY: a block contains all 16 bytes; the load allows unaligned input.
        unsafe { arch::vld1q_u8(block.as_ptr()) }
    };
    // SAFETY: the key holds exactly two u64 lanes.
    let key = arch::vreinterpretq_p64_u64(unsafe { arch::vld1q_u64(key.as_ptr()) });
    let lo_key = arch::vgetq_lane_p64::<0>(key);
    let mut acc = load(&initial);
    for block in blocks {
        let polynomial = arch::vreinterpretq_p64_u8(acc);
        let lo = arch::vmull_p64(arch::vgetq_lane_p64::<0>(polynomial), lo_key);
        let hi = arch::vmull_high_p64(polynomial, key);
        acc = arch::veorq_u8(
            arch::veorq_u8(
                arch::vreinterpretq_u8_p128(lo),
                arch::vreinterpretq_u8_p128(hi),
            ),
            load(block),
        );
    }
    let mut result = [0; 16];
    // SAFETY: the result holds exactly 16 bytes; the store allows unaligned output.
    unsafe { arch::vst1q_u8(result.as_mut_ptr(), acc) };
    result
}
