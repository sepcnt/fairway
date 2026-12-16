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
        avx512 => s.vectorize(#[inline(always)] || vector(s, input, threshold, output, pack_low_bytes,
            |s: fearless_simd::Avx512, bytes, mask, output| {
                s.compress_store_u8x64(bytes, mask, output).expect("input-sized output")
            })),
        avx2 => s.vectorize(#[inline(always)] || vector(s, input, threshold, output, pack_low_bytes, exact_store)),
        neon => s.vectorize(#[inline(always)] || vector(s, input, threshold, output, pack_low_bytes, exact_store)),
        wasm => s.vectorize(#[inline(always)] || vector(s, input, threshold, output,
            fearless_simd::WasmSimd128::pack_low_bytes,
            |s: fearless_simd::WasmSimd128, bytes, mask, output| {
                s.compress_store_u8x16(bytes, mask, output).expect("input-sized output")
            })),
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
    pack: impl Fn(S, [S::u32s; 4]) -> S::u8s,
    store: impl Fn(S, S::u8s, <S::u8s as SimdBase<S>>::Mask, &mut [u8]) -> (usize, &mut [u8]),
) -> usize {
    let lanes = S::f32s::LEN;
    let threshold_vec = S::u8s::splat(s, threshold);
    let mut rows = input.chunks_exact(4 * lanes);
    let mut written = 0;
    for row in &mut rows {
        let exp = |i| S::f32s::from_slice(s, &row[i * lanes..(i + 1) * lanes]).to_bits() >> 23u32;
        let bytes = pack(s, [exp(0), exp(1), exp(2), exp(3)]);
        let mask = bytes.simd_gt(threshold_vec);
        let (count, rest) = store(s, bytes, mask, output);
        written += count;
        output = rest;
    }
    written + scalar(rows.remainder(), threshold, output)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn pack_low_bytes<S: Simd>(s: S, rows: [S::u32s; 4]) -> S::u8s {
    let mask = S::u32s::splat(s, 255);
    let [a, b, c, d] = rows.map(|v| v & mask);
    a.narrow(b).narrow(c.narrow(d))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn exact_store<S: Simd>(
    _: S,
    bytes: S::u8s,
    mask: <S::u8s as SimdBase<S>>::Mask,
    output: &mut [u8],
) -> (usize, &mut [u8]) {
    let count = mask.to_bitmask().count_ones() as usize;
    let (prefix, rest) = output.split_at_mut(count);
    prefix.copy_from_slice(&bytes.compress(mask).as_slice()[..count]);
    (count, rest)
}
