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
    ($name:ident, $accumulate:ident, $wide:ident, $middle:ident, $narrow:ident, $add:expr) => {
        product!($name, $name, $name, $name, |matrix, vector, bias, output| {
            use fearless_simd::prelude::*;
            macro_rules! target {
                ($s:ident, $packet:ident) => {
                    $s.vectorize(
                        #[inline(always)]
                        || {
                            write_rows(
                                matrix, vector, bias, output,
                                #[inline(always)]
                                |a, b| dot::$accumulate::<_, fearless_simd::$packet<_>>($s, a, b),
                                $add,
                            )
                        },
                    )
                }
            }
            fairytile::select_simd!(
                s,
                avx512 => target!(s, $wide),
                avx2 => target!(s, $middle),
                portable => target!(s, $narrow),
                scalar => write_rows(
                    matrix, vector, bias, output,
                    |a: &[$name], b: &[$name]| a.iter().zip(b).map(|(&a, &b)| a * b).sum(),
                    $add,
                ),
            );
        });
    };
}

float_product!(f32, accumulate_f32, f32x16, f32x8, f32x4, |a, &b| a + b);
// Match Highway's AddScalar, which does the final bias addition in f32.
float_product!(f64, accumulate_f64, f64x8, f64x4, f64x2, |a, &b| f64::from(
    a as f32 + b as f32
));

#[cfg(feature = "half")]
product!(f16, dot::F16, dot::F16, dot::F16, |m, v, b, o| {
    write_rows(m, v, b, o, dot::f16, |a, b| {
        dot::F16::from_f32(a.to_f32() + b.to_f32())
    })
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
    use fearless_simd::prelude::*;
    let add = |a: f32, b: &dot::Bf16| a + b.to_f32();
    macro_rules! widened {
        ($s:ident) => {
            $s.vectorize(
                #[inline(always)]
                || {
                    write_rows(
                        m,
                        v,
                        b,
                        o,
                        #[inline(always)]
                        |a, b| dot::bf16_vector($s, a, b),
                        add,
                    )
                },
            )
        };
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    macro_rules! native_or_widened {
        ($s:ident, $feature:ident, $dot:ident) => {
            if let Some(native) = fearless_simd::$feature::new($s) {
                native.vectorize(
                    #[inline(always)]
                    |token| {
                        write_rows(
                            m,
                            v,
                            b,
                            o,
                            #[inline(always)]
                            |a, b| dot::$dot(token, a, b),
                            add,
                        )
                    },
                );
            } else {
                widened!($s);
            }
        };
    }
    fairytile::select_simd!(
        s,
        avx512 => native_or_widened!(s, Avx512Bf16, bf16_native_vector),
        avx2 => widened!(s),
        neon => native_or_widened!(s, NeonBf16, bf16_neon_vector),
        wasm => widened!(s),
        scalar => write_rows(m, v, b, o, dot::bf16_scalar, add),
    );
});
