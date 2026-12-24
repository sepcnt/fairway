// SPDX-License-Identifier: Apache-2.0 OR MIT

use core::arch::aarch64 as arch;

/// Proof that the AArch64 AES and NEON instructions are available.
#[derive(Clone, Copy, Debug)]
pub struct Aes(());

impl Aes {
    /// Detect AES support.
    #[inline]
    pub fn detect() -> Option<Self> {
        let supported = std::arch::is_aarch64_feature_detected!("aes")
            && std::arch::is_aarch64_feature_detected!("neon");
        supported.then_some(Self(()))
    }

    /// XOR the first key, then apply one full AES round per remaining key.
    /// Return the low word; an empty key schedule returns the input's low word.
    #[inline]
    pub fn full_rounds_low<const N: usize>(self, [lo, hi]: [u64; 2], keys: &[[u8; 16]; N]) -> u64 {
        // SAFETY: this token proves AES and NEON availability.
        unsafe { full_rounds_low(lo, hi, keys) }
    }
}

#[target_feature(enable = "aes,neon")]
#[inline]
fn full_rounds_low<const N: usize>(lo: u64, hi: u64, keys: &[[u8; 16]; N]) -> u64 {
    let Some((last, rounds)) = keys.split_last() else {
        return lo;
    };
    #[cfg(target_endian = "little")]
    let mut state =
        arch::vreinterpretq_u8_u64(arch::vsetq_lane_u64::<1>(hi, arch::vdupq_n_u64(lo)));
    #[cfg(target_endian = "big")]
    let mut state = {
        let block = [lo.to_le_bytes(), hi.to_le_bytes()];
        // SAFETY: block holds all 16 input bytes.
        unsafe { arch::vld1q_u8(block.as_flattened().as_ptr()) }
    };
    // SAFETY: each borrowed key holds 16 bytes; the byte load is unaligned.
    let load = |key: &[u8; 16]| unsafe { arch::vld1q_u8(key.as_ptr()) };
    // AESE applies its key before substitution. Fuse each whitening XOR
    // into the next round's AESE, including the initial whitening key.
    for key in rounds {
        state = arch::vaesmcq_u8(arch::vaeseq_u8(state, load(key)));
    }
    state = arch::veorq_u8(state, load(last));
    let mut low = [0; 8];
    // SAFETY: low has room for the eight bytes written by this store.
    unsafe { arch::vst1_u8(low.as_mut_ptr(), arch::vget_low_u8(state)) };
    u64::from_le_bytes(low)
}
