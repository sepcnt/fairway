// SPDX-License-Identifier: Apache-2.0 OR MIT

/// A nonempty power-of-two table of words for safe wrapped SIMD gather.
#[derive(Clone, Copy, Debug)]
pub struct WordTable<'a> {
    pub(crate) words: &'a [u32],
    pub(crate) mask: u32,
}

impl<'a> WordTable<'a> {
    /// Validate the extent once, including signed gather-index limits.
    #[inline]
    pub fn new(words: &'a [u32]) -> Option<Self> {
        if !words.len().is_power_of_two() || words.len() > (1usize << 31) {
            return None;
        }
        Some(Self {
            words,
            mask: (words.len() - 1) as u32,
        })
    }

    /// Read a word, wrapping the index by the table's power-of-two size.
    #[inline(always)]
    pub fn word(self, index: u32) -> u32 {
        self.words[(index & self.mask) as usize]
    }
}

/// A nonempty power-of-two table of i64 values for bounded SIMD gather.
#[derive(Clone, Copy, Debug)]
pub struct QwordTable<'a> {
    pub(crate) words: &'a [i64],
    pub(crate) mask: i64,
}
impl<'a> QwordTable<'a> {
    /// Validate a nonempty, power-of-two extent once.
    #[inline]
    pub fn new(words: &'a [i64]) -> Option<Self> {
        words.len().is_power_of_two().then(|| Self {
            words,
            mask: (words.len() - 1) as i64,
        })
    }
    /// Read an element with the index wrapped to the table extent.
    #[inline(always)]
    pub fn word(self, index: i64) -> i64 {
        self.words[(index & self.mask) as usize]
    }
}

#[test]
fn wrapped_gathers_match_scalar_indexing() {
    use crate::native::Native;
    use fearless_simd::prelude::*;
    assert!(WordTable::new(&[]).is_none());
    assert!(QwordTable::new(&[1, 2, 3]).is_none());
    fn exercise<S: Native>(s: S) {
        let words = WordTable::new(&[11, 22, 33, 44]).unwrap();
        let indices = S::u32s::from_fn(s, |i| u32::MAX - i as u32);
        let got = s.gather_word_table(words, indices);
        for (i, v) in got.as_slice().iter().enumerate() {
            assert_eq!(*v, words.word(indices[i]));
        }
        let qwords = QwordTable::new(&[-2, 8, 16, -32]).unwrap();
        let indices = S::i64s::from_fn(s, |i| i as i64 - 3);
        let got = s.gather_qword_table(qwords, indices);
        for (i, v) in got.as_slice().iter().enumerate() {
            assert_eq!(*v, qwords.word(indices[i]));
        }
    }
    let level = fearless_simd::Level::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if let Some(s) = level.as_sse2() {
            exercise(s);
        }
        if let Some(s) = level.as_avx2() {
            exercise(s);
        }
        if let Some(s) = level.as_avx512() {
            exercise(s);
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(s) = level.as_wasm_simd128() {
        exercise(s);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(s) = level.as_neon() {
        exercise(s);
    }
}
