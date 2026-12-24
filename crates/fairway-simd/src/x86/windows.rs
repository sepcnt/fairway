use super::arch;
use fearless_simd::{Avx512, SimdInto, u8x64, u64x8};

fearless_simd::kernel!(
    /// Extract one byte per control, rotating within the corresponding 64-bit word.
    #[inline(always)]
    pub fn byte_windows(s: Avx512, value: u64x8<Avx512>, controls: u8x64<Avx512>) -> u8x64<Avx512> {
        arch::_mm512_multishift_epi64_epi8(controls.into(), value.into()).simd_into(s)
    }
);

#[cfg(test)]
#[test]
fn byte_windows_wrap_within_each_word() {
    use fearless_simd::{Level, SimdBase, SimdFrom};
    let Some(s) = Level::new().as_avx512() else {
        return;
    };
    let words = core::array::from_fn(|i| 0xfedcba9876543210_u64 ^ (1_u64 << i));
    let shifts = core::array::from_fn(|i| [0, 1, 7, 8, 56, 63, 64, 255][i % 8]);
    let result = byte_windows(s, u64x8::simd_from(s, words), u8x64::simd_from(s, shifts));
    for (i, &byte) in result.as_slice().iter().enumerate() {
        let rotated = words[i / 8].rotate_right(u32::from(shifts[i]));
        assert_eq!(byte, rotated.to_le_bytes()[0]);
    }
}
