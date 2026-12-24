// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::arch::{_mm256_mask_loadu_epi32, _mm256_mask_storeu_epi32, _mm256_set1_epi32};

use fearless_simd::{Avx512, i32x8, prelude::*};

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
