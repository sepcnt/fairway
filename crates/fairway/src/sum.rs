//! Four-stream reductions over ordinary slices.

use fearless_simd::prelude::*;

/// Sequential f32 sum, respecting source order.
#[inline(never)]
pub fn f32_scalar(input: &[f32]) -> f32 {
    input.iter().copied().sum()
}

/// Sequential i32 sum, wrapping on overflow.
pub fn i32_scalar(input: &[i32]) -> i32 {
    input.iter().copied().fold(0, i32::wrapping_add)
}

macro_rules! sum {
    ($(#[$dispatch:meta])* $name:ident, $element:ty, $vectors:ident, $scalar:ident, $kernel:ident, $combine:expr, $zero:expr, $ordered_tail:literal, $avx2:ident) => {
        /// Reduce four independent SIMD streams, then sum the remaining lanes.
        $(#[$dispatch])*
        pub fn $name(input: &[$element]) -> $element {
            fairytile::select_simd!(
                s,
                avx512 => s.vectorize(#[inline(always)] || $kernel(s, input)),
                avx2 => s.vectorize(#[inline(always)] || $avx2(s, input)),
                portable => s.vectorize(#[inline(always)] || $kernel(s, input)),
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

// Fixed packets keep the four ordered streams in registers through the tail.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn sum_f32_avx2(s: fearless_simd::Avx2, input: &[f32]) -> f32 {
    use fearless_simd::f32x8;

    let zero = f32x8::splat(s, 0.0);
    let (mut x0, mut x1, mut x2, mut x3) = (zero, zero, zero, zero);
    let load = |row: &[f32; 8]| f32x8::load_array_ref(s, row);
    let (blocks, tail) = input.as_chunks::<32>();
    for block in blocks {
        let [a, b, c, d] = block.as_chunks::<8>().0 else {
            unreachable!("four packets")
        };
        x0 += load(a);
        x1 += load(b);
        x2 += load(c);
        x3 += load(d);
    }
    let (whole, partial) = tail.as_chunks::<8>();
    match whole {
        [] => {}
        [a] => x2 += load(a),
        [a, b] => {
            x1 += load(a);
            x2 += load(b);
        }
        [a, b, c] => {
            x0 += load(a);
            x1 += load(b);
            x2 += load(c);
        }
        _ => unreachable!("at most three full tail packets"),
    }
    if !partial.is_empty() {
        let mut last = [0.0; 8];
        last[..partial.len()].copy_from_slice(partial);
        x3 += load(&last);
    }
    ((x0 + x1) + (x2 + x3)).reduce_sum()
}

sum!(
    #[inline]
    f32,
    f32,
    f32s,
    f32_scalar,
    sum_f32,
    |a, b| a + b,
    0.0,
    true,
    sum_f32_avx2
);
sum!(
    i32,
    i32,
    i32s,
    i32_scalar,
    sum_i32,
    i32::wrapping_add,
    0,
    false,
    sum_i32
);
