//! Sum the nibble values of uppercase ASCII hexadecimal digits.

use fearless_simd::prelude::*;

#[inline(always)]
fn digit(byte: u8) -> u32 {
    let decimal = byte.wrapping_sub(b'0');
    let letter = byte.wrapping_sub(b'A');
    u32::from(decimal) * u32::from(decimal < 10) + (u32::from(letter) + 10) * u32::from(letter < 6)
}

/// Sums the values of the digits, ignoring other bytes.
/// The result wraps modulo 2³² and is returned as a signed integer.
pub fn sum_ascii(input: &[u8]) -> i32 {
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || accumulate(s, input)),
        scalar => sum_ascii_scalar(input),
    )
}

/// Scalar-source counterpart to [`sum_ascii`].
pub fn sum_ascii_scalar(input: &[u8]) -> i32 {
    input
        .iter()
        .fold(0_u32, |sum, &byte| sum.wrapping_add(digit(byte))) as i32
}

#[inline(always)]
fn accumulate<S: Simd>(s: S, input: &[u8]) -> i32 {
    let lanes = S::u8s::LEN;
    let ones = S::i16s::splat(s, 1);
    let zero = S::u8s::splat(s, 0);
    let mut sum = S::i32s::splat(s, 0);
    let mut blocks = input.chunks_exact(lanes);
    for block in &mut blocks {
        let bytes = S::u8s::from_slice(s, block);
        let decimal = bytes - b'0';
        let letter = bytes - b'A';
        let nibble = decimal.simd_lt(S::u8s::splat(s, 10)).select(decimal, zero)
            | letter
                .simd_lt(S::u8s::splat(s, 6))
                .select(letter + 10, zero);
        let (lo, hi) = nibble.widen();
        // With at most 30 per lane, widening and a signed pairwise sum are exact.
        sum += (lo + hi).cast_signed().pairwise_dot_product(ones);
    }
    sum.reduce_sum()
        .wrapping_add(sum_ascii_scalar(blocks.remainder()))
}
