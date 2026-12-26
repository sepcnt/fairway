//! Row-major matrix-vector products, with an optional row bias.

use crate::dot;
use rayon::{ThreadPool, prelude::*};

struct Product<'a, A, B> {
    matrix: &'a [A],
    vector: &'a [B],
    bias: Option<&'a [B]>,
    pool: Option<&'a ThreadPool>,
}

impl<A: Sync, B: Sync> Product<'_, A, B> {
    fn write<R: Send>(
        self,
        output: &mut [R],
        write_rows: impl Fn(&[A], &[B], Option<&[B]>, &mut [R]) + Sync,
    ) -> Option<()> {
        let rows = output.len();
        let cols = self.vector.len();
        if self.matrix.len() != rows.checked_mul(cols)?
            || self.bias.is_some_and(|bias| bias.len() != rows)
        {
            return None;
        }
        if rows == 0 {
            return Some(());
        }
        if cols == 0 {
            write_rows(self.matrix, self.vector, self.bias, output);
            return Some(());
        }

        let rows_per_chunk = 64 / size_of::<R>();
        if let Some(pool) = self
            .pool
            .filter(|p| rows > rows_per_chunk && p.current_num_threads() > 1)
        {
            pool.install(|| {
                self.matrix
                    .par_chunks(rows_per_chunk * cols)
                    .zip(output.par_chunks_mut(rows_per_chunk))
                    .enumerate()
                    .for_each(|(i, (matrix, output))| {
                        let first = i * rows_per_chunk;
                        let bias = self.bias.map(|bias| &bias[first..first + output.len()]);
                        write_rows(matrix, self.vector, bias, output);
                    });
            });
        } else {
            write_rows(self.matrix, self.vector, self.bias, output);
        }
        Some(())
    }
}

#[inline(always)]
fn write_rows<A, B, R: Copy>(
    matrix: &[A],
    vector: &[B],
    bias: Option<&[B]>,
    output: &mut [R],
    dot: impl Fn(&[A], &[B]) -> R,
    add: impl Fn(R, &B) -> R,
) {
    if vector.is_empty() {
        // A zero-column matrix has one empty dot product per row.
        let value = dot(&[], vector);
        if let Some(bias) = bias {
            for (dst, bias) in output.iter_mut().zip(bias) {
                *dst = add(value, bias);
            }
        } else {
            output.fill(value);
        }
        return;
    }

    // Specialize small rows, then groups of eight with or without a
    // separate bias column. Share the vector loads across rows.
    macro_rules! fixed_rows {
        ($($n:literal),+) => {
            match vector.len() {
                $($n => {
                    let v = &vector[..$n];
                    for (dst, row) in output.iter_mut().zip(matrix.as_chunks::<$n>().0) {
                        *dst = dot(row, v);
                    }
                    true
                })+
                _ => false,
            }
        };
    }
    // Extend f32 outputs through 32 columns and one past each group.
    // Doing this for f64 can push its existing kernels out of line.
    if size_of::<R>() == 4
        && fixed_rows!(
            17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 33, 41, 49, 57
        )
        || size_of::<R>() >= 4
            && fixed_rows!(
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24, 31, 32, 39, 40, 47,
                48, 55, 56, 63, 64
            )
    {
        if let Some(bias) = bias {
            for (dst, bias) in output.iter_mut().zip(bias) {
                *dst = add(*dst, bias);
            }
        }
        return;
    }

    let rows = matrix.chunks_exact(vector.len());
    match bias {
        Some(bias) => {
            for ((dst, row), bias) in output.iter_mut().zip(rows).zip(bias) {
                *dst = add(dot(row, vector), bias);
            }
        }
        None => {
            for (dst, row) in output.iter_mut().zip(rows) {
                *dst = dot(row, vector);
            }
        }
    }
}

macro_rules! product {
    ($name:ident, $mat:ty, $vec:ty, $out:ty, $dot:expr) => {
        /// Write a row-major matrix-vector product. Pass a bias slice for
        /// MatVecAdd or `None` for MatVec. Returns `None` on a shape mismatch.
        pub fn $name(
            matrix: &[$mat],
            vector: &[$vec],
            bias: Option<&[$vec]>,
            output: &mut [$out],
            pool: Option<&ThreadPool>,
        ) -> Option<()> {
            Product {
                matrix,
                vector,
                bias,
                pool,
            }
            .write(output, $dot)
        }
    };
}

// Select the target once per serial matrix or parallel output chunk.
macro_rules! float_product {
    ($name:ident, $accumulate:ident, $add:expr) => {
        float_product!(
            $name, $name, $accumulate,
            |a: &[$name], b: &[$name]| a.iter().zip(b).map(|(&a, &b)| a * b).sum(),
            $add
        );
    };
    ($name:ident, $ty:ty, $accumulate:ident, $scalar:expr, $add:expr) => {
        product!($name, $ty, $ty, $ty, |matrix, vector, bias, output| {
            use fearless_simd::prelude::*;
            fairytile::select_simd!(
                s,
                simd => s.vectorize(
                    #[inline(always)]
                    || write_rows(
                        matrix, vector, bias, output,
                        #[inline(always)]
                        |a, b| dot::$accumulate(s, a, b),
                        $add,
                    ),
                ),
                scalar => write_rows(
                    matrix, vector, bias, output,
                    $scalar,
                    $add,
                ),
            );
        });
    };
}

float_product!(f32, accumulate_f32, |a, &b| a + b);
// Match Highway's AddScalar, which does the final bias addition in f32.
float_product!(f64, accumulate_f64, |a, &b| f64::from(a as f32 + b as f32));

#[cfg(feature = "half")]
float_product!(f16, dot::F16, f16_vector, dot::f16_scalar, |a, b| {
    dot::F16::from_f32(a.to_f32() + b.to_f32())
});

#[cfg(feature = "half")]
product!(bf16_f32, dot::Bf16, f32, f32, |m, v, b, o| {
    use fearless_simd::prelude::*;
    fairytile::select_simd!(
        s,
        simd => s.vectorize(
            #[inline(always)]
            || write_rows(
                m, v, b, o,
                #[inline(always)]
                |mat, vec| dot::f32_bf16_vector(s, vec, mat),
                |a, &b| a + b,
            ),
        ),
        scalar => write_rows(
            m, v, b, o,
            |mat, vec| dot::f32_bf16_scalar(vec, mat),
            |a, &b| a + b,
        ),
    );
});
#[cfg(feature = "half")]
product!(bf16, dot::Bf16, dot::Bf16, f32, |m, v, b, o| {
    let add = |x: f32, y: &dot::Bf16| x + y.to_f32();
    macro_rules! rows {
        ($kernel:path) => { write_rows(m, v, b, o, $kernel, add) };
        ($kernel:path, $($arg:expr),+) => {
            // Keep the row dot inside the selected target-feature context.
            write_rows(m, v, b, o, #[inline(always)] |x, y| $kernel($($arg,)+ x, y), add)
        };
    }
    dot::dispatch_bf16!(rows);
});
