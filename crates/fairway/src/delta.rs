//! Adjacent floating-point differences.

use fearless_simd::prelude::*;

/// Store adjacent differences over the common prefix. The first
/// output is the first input; the rest is `input[i] - input[i - 1]`.
pub fn f32(input: &[f32], output: &mut [f32]) {
    let n = input.len().min(output.len());
    if n == 0 {
        return;
    }
    let (input, output) = (&input[..n], &mut output[..n]);
    output[0] = input[0];
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || kernel(s, input, output)),
        scalar => differences(&input[1..], input, &mut output[1..]),
    );
}

#[inline(always)]
fn kernel<S: Simd>(s: S, input: &[f32], output: &mut [f32]) {
    let lanes = S::f32s::LEN;
    let head = lanes.min(input.len());
    differences(&input[1..head], input, &mut output[1..head]);
    if head == input.len() {
        return;
    }
    let mut current = input[head..].chunks_exact(lanes);
    let mut previous = input[head - 1..input.len() - 1].chunks_exact(lanes);
    let mut output = output[head..].chunks_exact_mut(lanes);
    for ((a, prev), out) in current.by_ref().zip(previous.by_ref()).zip(output.by_ref()) {
        (S::f32s::from_slice(s, a) - S::f32s::from_slice(s, prev)).store_slice(out);
    }
    differences(
        current.remainder(),
        previous.remainder(),
        output.into_remainder(),
    );
}

#[inline]
fn differences(current: &[f32], previous: &[f32], output: &mut [f32]) {
    for ((&a, &b), out) in current.iter().zip(previous).zip(output) {
        *out = a - b;
    }
}
