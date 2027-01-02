//! SIMD extraction and compaction of biased binary32 exponents.

use fearless_simd::prelude::*;

#[inline]
fn exponent(value: f32) -> u8 {
    ((value.to_bits() >> 23) & 255) as u8
}

/// Writes the exponents strictly greater than the threshold's exponent.
/// Returns the length written; the input and output must have equal capacity
/// or the output must be longer. The output suffix is left unchanged.
pub fn filter(input: &[f32], threshold: f32, output: &mut [u8]) -> usize {
    assert!(output.len() >= input.len());
    let threshold = exponent(threshold);
    fairytile::select_simd!(
        s,
        avx512 => s.vectorize(#[inline(always)] || vector(s, input, threshold, output,
            |s: fearless_simd::Avx512, bytes, mask, output| {
                fairway_simd::x86::compress_store_u8x64(s, bytes, mask, output).expect("input-sized output")
            })),
        avx2 => s.vectorize(#[inline(always)] || vector(s, input, threshold, output, exact_store)),
        portable => s.vectorize(#[inline(always)] || vector(s, input, threshold, output, exact_store)),
        scalar => scalar(input, threshold, output),
    )
}

/// Scalar-source counterpart to [`filter`].
pub fn filter_scalar(input: &[f32], threshold: f32, output: &mut [u8]) -> usize {
    assert!(output.len() >= input.len());
    scalar(input, exponent(threshold), output)
}

#[inline]
fn scalar(input: &[f32], threshold: u8, output: &mut [u8]) -> usize {
    let mut written = 0;
    for &value in input {
        let exp = exponent(value);
        if exp > threshold {
            output[written] = exp;
            written += 1;
        }
    }
    written
}

#[inline(always)]
fn vector<S: Simd>(
    s: S,
    input: &[f32],
    threshold: u8,
    mut output: &mut [u8],
    store: impl Fn(S, S::u8s, <S::u8s as SimdBase<S>>::Mask, &mut [u8]) -> (usize, &mut [u8]),
) -> usize {
    let lanes = S::f32s::LEN;
    let threshold_vec = S::u8s::splat(s, threshold);
    let mut rows = input.chunks_exact(4 * lanes);
    let mut written = 0;
    for row in &mut rows {
        let exp = |i| S::f32s::from_slice(s, &row[i * lanes..(i + 1) * lanes]).to_bits() >> 23u32;
        let bytes = if S::u8s::LEN == 64 && cfg!(target_endian = "little") {
            // Two-source permutations collect the low halfwords and then
            // the low bytes in order, without stitching narrowed halves.
            let words = |i| exp(i).bitcast::<S::u16s>();
            let (lo, _) = words(0).deinterleave(words(1));
            let (hi, _) = words(2).deinterleave(words(3));
            lo.bitcast::<S::u8s>()
                .deinterleave(hi.bitcast::<S::u8s>())
                .0
        } else {
            exp(0).narrow(exp(1)).narrow(exp(2).narrow(exp(3)))
        };
        let mask = bytes.simd_gt(threshold_vec);
        let (count, rest) = store(s, bytes, mask, output);
        written += count;
        output = rest;
    }
    written + scalar(rows.remainder(), threshold, output)
}

#[inline(always)]
fn exact_store<S: Simd>(
    s: S,
    bytes: S::u8s,
    mask: <S::u8s as SimdBase<S>>::Mask,
    output: &mut [u8],
) -> (usize, &mut [u8]) {
    let count = mask.to_bitmask().count_ones() as usize;
    if S::u8s::LEN == 16 {
        if count == 0 {
            return (0, output);
        }
        // Each full input block leaves room for a full output vector.
        // Blend the untouched suffix instead of a variable-size memcpy.
        let dst = &mut output[..S::u8s::LEN];
        let lanes = S::u8s::from_fn(s, |i| i as u8);
        let live = lanes.simd_lt(S::u8s::splat(s, count as u8));
        live.select(bytes.compress(mask), S::u8s::from_slice(s, dst))
            .store_slice(dst);
        return (count, &mut output[count..]);
    }
    let (prefix, rest) = output.split_at_mut(count);
    prefix.copy_from_slice(&bytes.compress(mask).as_slice()[..count]);
    (count, rest)
}
