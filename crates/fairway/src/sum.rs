//! Four-stream reductions over ordinary slices.

use fearless_simd::prelude::*;

/// Sequential f32 sum, respecting source order.
pub fn f32_scalar(input: &[f32]) -> f32 {
    input.iter().copied().sum()
}

/// Sequential i32 sum, wrapping on overflow.
pub fn i32_scalar(input: &[i32]) -> i32 {
    input.iter().copied().fold(0, i32::wrapping_add)
}

macro_rules! sum {
    ($name:ident, $element:ty, $vectors:ident, $scalar:ident, $kernel:ident, $combine:expr, $zero:expr, $ordered_tail:literal) => {
        /// Reduce four independent SIMD streams, then sum the remaining lanes.
        pub fn $name(input: &[$element]) -> $element {
            fairytile::select_simd!(
                s,
                simd => s.vectorize(#[inline(always)] || $kernel(s, input)),
                scalar => $scalar(input),
            )
        }

        #[inline(always)]
        fn $kernel<S: Simd>(s: S, input: &[$element]) -> $element {
            let width = S::$vectors::LEN;
            let mut acc = [S::$vectors::splat(s, $zero); 4];
            let mut blocks = input.chunks_exact(4 * width);
            for block in blocks.by_ref() {
                macro_rules! row {
                    ($i:literal) => {
                        acc[$i] += S::$vectors::from_slice(s, &block[$i * width..($i + 1) * width]);
                    }
                }
                fairytile::unroll!(4, row!);
            }
            if $ordered_tail {
                let rest = blocks.remainder().chunks_exact(width);
                // Highway's fallthrough leaves accumulator 3 for the
                // zero-padded partial packet. Full packets occupy the
                // last slots among accumulators 0, 1 and 2.
                let first = 3 - rest.len();
                let tail = rest.remainder();
                for (total, row) in acc[first..3].iter_mut().zip(rest) {
                    *total += S::$vectors::from_slice(s, row);
                }
                if !tail.is_empty() {
                    let mut partial = S::$vectors::splat(s, $zero);
                    partial.as_mut_slice()[..tail.len()].copy_from_slice(tail);
                    acc[3] += partial;
                }
                let [a, b, c, d] = acc;
                ((a + b) + (c + d)).reduce_sum()
            } else {
                let [a, b, c, mut d] = acc;
                let mut rest = blocks.remainder().chunks_exact(width);
                for row in rest.by_ref() {
                    d += S::$vectors::from_slice(s, row);
                }
                let body = ((a + b) + (c + d)).reduce_sum();
                ($combine)(body, $scalar(rest.remainder()))
            }
        }
    };
}

sum!(f32, f32, f32s, f32_scalar, sum_f32, |a, b| a + b, 0.0, true);
sum!(
    i32,
    i32,
    i32s,
    i32_scalar,
    sum_i32,
    i32::wrapping_add,
    0,
    false
);
