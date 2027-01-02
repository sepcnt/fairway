//! Adjacent floating-point differences.
//!
//! The first value is copied unchanged. Each later value is the
//! difference between two consecutive input elements.
//!
//! ```
//! use fairway::delta;
//! let mut xs = [4.0, 7.5, 6.0];
//! assert_eq!(delta::differences(&xs), [4.0, 3.5, -1.5]);
//! delta::differences_in_place(&mut xs);
//! assert_eq!(xs, [4.0, 3.5, -1.5]);
//! ```

use fearless_simd::prelude::*;

/// Compute one difference per input, retaining the first value.
#[inline]
pub fn differences(input: &[f32]) -> Vec<f32> {
    differences_in(input, std::alloc::Global)
}

/// Compute adjacent differences in a new vector backed by `alloc`.
#[inline]
pub fn differences_in<A: std::alloc::Allocator>(input: &[f32], alloc: A) -> Vec<f32, A> {
    let mut out = crate::filled_in(0.0, input.len(), alloc);
    differences_into(input, &mut out);
    out
}

/// Write differences over the common prefix and return the part written.
/// Any extra output elements remain untouched.
// Keep the NEON packet loop separate from the caller's surrounding loop.
#[cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), inline)]
pub fn differences_into<'a>(input: &[f32], output: &'a mut [f32]) -> &'a mut [f32] {
    let n = input.len().min(output.len());
    let (input, output) = (&input[..n], &mut output[..n]);
    if n == 0 {
        return output;
    }
    output[0] = input[0];
    fairytile::select_simd!(
        s,
        simd => s.vectorize(#[inline(always)] || kernel(s, input, output)),
        scalar => subtract(&input[1..], input, &mut output[1..]),
    );
    output
}

/// Replace each value after the first by its difference from its predecessor.
/// Works back to front without allocating a temporary buffer.
#[inline]
pub fn differences_in_place(xs: &mut [f32]) {
    fn run<S: Simd>(s: S, xs: &mut [f32]) {
        s.vectorize(
            #[inline(always)]
            || {
                let lanes = S::f32s::LEN;
                let mut end = xs.len();
                while end > lanes {
                    let start = end - lanes;
                    let a = S::f32s::from_slice(s, &xs[start..end]);
                    let b = S::f32s::from_slice(s, &xs[start - 1..end - 1]);
                    (a - b).store_slice(&mut xs[start..end]);
                    end = start;
                }
                backwards(&mut xs[..end]);
            },
        );
    }
    fairytile::select_simd!(s, simd => run(s, xs), scalar => backwards(xs));
}

#[inline]
fn backwards(xs: &mut [f32]) {
    for i in (1..xs.len()).rev() {
        xs[i] -= xs[i - 1];
    }
}

#[inline(always)]
fn kernel<S: Simd>(s: S, input: &[f32], output: &mut [f32]) {
    let lanes = S::f32s::LEN;
    let head = lanes.min(input.len());
    subtract(&input[1..head], input, &mut output[1..head]);
    if head == input.len() {
        return;
    }
    let mut current = input[head..].chunks_exact(lanes);
    let mut previous = input[head - 1..input.len() - 1].chunks_exact(lanes);
    let mut output = output[head..].chunks_exact_mut(lanes);
    for ((a, prev), out) in current.by_ref().zip(previous.by_ref()).zip(output.by_ref()) {
        (S::f32s::from_slice(s, a) - S::f32s::from_slice(s, prev)).store_slice(out);
    }
    subtract(
        current.remainder(),
        previous.remainder(),
        output.into_remainder(),
    );
}

#[inline]
fn subtract(current: &[f32], previous: &[f32], output: &mut [f32]) {
    for ((&a, &b), out) in current.iter().zip(previous).zip(output) {
        *out = a - b;
    }
}
