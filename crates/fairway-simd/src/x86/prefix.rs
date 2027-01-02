// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch::{self, _mm256_mask_loadu_epi32, _mm256_mask_storeu_epi32, _mm256_set1_epi32};

use fearless_simd::{Avx2, Avx512, i32x8, prelude::*, u8x64, u16x16, u16x32};

#[inline(always)]
fn prefix_mask(len: usize) -> u8 {
    ((1_u16 << len.min(8)) - 1).to_le_bytes()[0]
}

/// Load up to the first eight words, filling lanes beyond the source.
#[inline(always)]
pub fn load_i32x8_prefix(s: Avx512, source: &[i32], fill: i32) -> i32x8<Avx512> {
    fearless_simd::kernel!(
        #[inline(always)]
        fn load(token: Avx512, source: &[i32], fill: i32) -> i32x8<Avx512> {
            let mask = prefix_mask(source.len());
            // SAFETY: the mask enables only live elements in the borrow.
            unsafe { _mm256_mask_loadu_epi32(_mm256_set1_epi32(fill), mask, source.as_ptr()) }
                .simd_into(token)
        }
    );
    load(s, source, fill)
}

/// Store up to eight words without touching memory beyond the destination.
#[inline(always)]
pub fn store_i32x8_prefix(s: Avx512, values: i32x8<Avx512>, destination: &mut [i32]) {
    fearless_simd::kernel!(
        #[inline(always)]
        fn store(_token: Avx512, values: i32x8<Avx512>, destination: &mut [i32]) {
            let mask = prefix_mask(destination.len());
            // SAFETY: all enabled lanes are in the exclusive borrow.
            unsafe { _mm256_mask_storeu_epi32(destination.as_mut_ptr(), mask, values.into()) };
        }
    );
    store(s, values, destination);
}

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn load_u16x16_prefix(s: Avx2, src: &[u16]) -> u16x16<Avx2> {
        let n = src.len().min(16);
        let pairs = arch::_mm256_set1_epi32((n / 2) as i32);
        let lanes = arch::_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mask = arch::_mm256_cmpgt_epi32(pairs, lanes);
        // SAFETY: each enabled unaligned read covers a complete
        // pair. A final odd halfword is loaded separately.
        let mut data = unsafe { arch::_mm256_maskload_epi32(src.as_ptr().cast(), mask) };
        if !n.is_multiple_of(2) {
            let last = arch::_mm256_set1_epi32(i32::from(src[n - 1]));
            data = arch::_mm256_or_si256(
                data,
                arch::_mm256_and_si256(last, arch::_mm256_cmpeq_epi32(lanes, pairs)),
            );
        }
        data.simd_into(s)
    }
);

fearless_simd::kernel!(
    #[inline(always)]
    pub(crate) fn load_u16x32_prefix(s: Avx512, src: &[u16]) -> u16x32<Avx512> {
        let mask = ((1u64 << src.len().min(32)) - 1) as u32;
        // SAFETY: the mask enables only live halfwords in the borrow.
        unsafe { arch::_mm512_maskz_loadu_epi16(mask, src.as_ptr().cast()) }.simd_into(s)
    }
);

const fn byte_mask(n: usize) -> u64 {
    assert!(n <= 64);
    ((1u128 << n) - 1) as u64
}

fearless_simd::kernel!(
    /// Write only the first N bytes of a register.
    #[inline(always)]
    pub fn store_u8x64_prefix<const N: usize>(_s: Avx512, bytes: u8x64<Avx512>, out: &mut [u8; N]) {
        let mask = const { byte_mask(N) };
        // SAFETY: only the N bytes of the exclusive array are enabled.
        unsafe { arch::_mm512_mask_storeu_epi8(out.as_mut_ptr().cast(), mask, bytes.into()) }
    }
);

fearless_simd::kernel!(
    /// Load up to 64 bytes, filling the remaining lanes with zero.
    #[inline(always)]
    pub fn load_u8x64_prefix(s: Avx512, src: &[u8]) -> u8x64<Avx512> {
        let mask = byte_mask(src.len().min(64));
        // SAFETY: the mask enables only readable bytes in the slice.
        unsafe { arch::_mm512_maskz_loadu_epi8(mask, src.as_ptr().cast()) }.simd_into(s)
    }
);

#[cfg(test)]
#[test]
fn partial_words_respect_slice_boundaries() {
    let Some(s) = fearless_simd::Level::new().as_avx512() else {
        return;
    };
    let words = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    for n in 0..=words.len() {
        let v = load_i32x8_prefix(s, &words[..n], -1);
        let mut full = [-1; 8];
        let len = n.min(8);
        full[..len].copy_from_slice(&words[..len]);
        assert_eq!(v.as_slice(), full);
        let mut out = [-2; 11];
        store_i32x8_prefix(s, v, &mut out[1..1 + n]);
        let mut expected = [-2; 11];
        expected[1..1 + len].copy_from_slice(&words[..len]);
        assert_eq!(out, expected);
    }
}

#[test]
fn byte_prefixes_leave_inactive_lanes_alone() {
    fn check<const N: usize>(s: Avx512) {
        let bytes = core::array::from_fn::<_, 66, _>(|i| i as u8 + 1);
        let block = load_u8x64_prefix(s, bytes[1..].first_chunk::<N>().unwrap());
        assert_eq!(&block.as_slice()[..N], &bytes[1..1 + N]);
        assert!(block.as_slice()[N..].iter().all(|&b| b == 0));
        let mut dst = [0xff; 66];
        store_u8x64_prefix(s, block, dst[1..].first_chunk_mut::<N>().unwrap());
        assert_eq!(dst[0], 0xff);
        assert_eq!(&dst[1..1 + N], &bytes[1..1 + N]);
        assert!(dst[1 + N..].iter().all(|&b| b == 0xff));
    }
    if let Some(s) = fearless_simd::Level::new().as_avx512() {
        check::<0>(s);
        check::<1>(s);
        check::<48>(s);
        check::<63>(s);
        check::<64>(s);
        let bytes = core::array::from_fn::<_, 67, _>(|i| i as u8);
        for n in 0..=66 {
            let v = load_u8x64_prefix(s, &bytes[1..1 + n]);
            let used = n.min(64);
            assert_eq!(&v.as_slice()[..used], &bytes[1..1 + used]);
            assert!(v.as_slice()[used..].iter().all(|&b| b == 0));
        }
    }
}
