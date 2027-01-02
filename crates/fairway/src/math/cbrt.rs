//! Signed cube root from an exponent-indexed reciprocal-root approximation.
//!
//! Based on the pinned Highway algorithm, adapted there from the JPEG XL
//! project ([BSD license](https://github.com/libjxl/libjxl/blob/main/LICENSE)).
#![allow(clippy::excessive_precision)]

macro_rules! cbrt {
    ($module:ident, $t:ident, $u:ty, $mant:literal, $top:literal, $bias:literal,
     $offset:literal, $step:literal, $scale:literal, $inv_scale:literal;
     $($seed:literal),+ $(,)?) => {
        /// Cube root kernels for this floating-point width.
        pub mod $module {
            const SEED: &[$t] = &[$($seed),+];
            const LOW_MANT: $u = (1 << $top) - 1;
            const INIT_EXP: $u = $bias + $offset;

            /// Cube root, including subnormals and signed zero.
            #[inline]
            pub fn cbrt(value: $t) -> $t {
                cbrt_with_subnormals::<true>(value)
            }

            #[inline]
            pub(crate) fn cbrt_with_subnormals<const SUBNORMALS: bool>(value: $t) -> $t {
                let abs = value.abs();
                if abs == 0.0 || !abs.is_finite() {
                    return value;
                }
                let subnormal = SUBNORMALS && abs < <$t>::MIN_POSITIVE;
                let x = if subnormal { abs * $scale } else { abs };
                let bits = x.to_bits();
                let exponent = (bits >> $mant) + (3 * $offset - $bias);
                let quotient = (exponent * 0x5556) >> 16;
                let remainder = exponent - 3 * quotient;
                let top = (bits >> ($mant - $top)) & LOW_MANT;
                let index = ((remainder << $top) | top) as usize;
                let factor = <$t>::from_bits((INIT_EXP - quotient) << $mant);
                let mut r = SEED[index] * factor;
                let third = x * (1.0 / 3.0);
                for _ in 0..$step {
                    r *= (-(third * r)).mul_add(r * r, 4.0 / 3.0);
                }
                let y = r * r * x;
                let y = y * (-2.0 as $t / 3.0).mul_add(y * r, 5.0 / 3.0);
                (if subnormal { y * $inv_scale } else { y }).copysign(value)
            }

            /// Lane-wise cube root with the same refinement and subnormal handling.
            #[inline(always)]
            pub fn vector_cbrt<S, V>(value: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                vector_cbrt_with_subnormals::<S, V, true>(value)
            }

            #[inline(always)]
            pub(crate) fn vector_cbrt_with_subnormals<S, V, const SUBNORMALS: bool>(value: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $t>,
            {
                use fearless_simd::prelude::*;
                let token = value.token();
                let abs = value.abs();
                let subnormal = abs.simd_lt(<$t>::MIN_POSITIVE);
                let x = if SUBNORMALS { subnormal.select(abs * $scale, abs) } else { abs };
                let bits = x.to_bits();
                let exponent = (bits >> $mant) + (3 * $offset - $bias);
                let quotient = (exponent * 0x5556) >> 16;
                let remainder = exponent - quotient * 3;
                let top = (bits >> ($mant - $top)) & LOW_MANT;
                let index = (remainder << $top) | top;
                // Seed lookup is kept in registers without a lane-dependent
                // array access. Entries are compile-time constants.
                let mut seed = V::splat(token, SEED[0]);
                for (i, &value) in SEED[1..].iter().enumerate() {
                    seed = index.simd_eq((i + 1) as $u).select(V::splat(token, value), seed);
                }
                let exponent = V::Bits::splat(token, INIT_EXP) - quotient;
                let factor = V::from_bits(exponent << $mant);
                let mut r = seed * factor;
                let third = x * (1.0 / 3.0);
                for _ in 0..$step {
                    r *= (-(third * r)).mul_add_precise(r * r, 4.0 / 3.0);
                }
                let y = r * r * x;
                let y = y * (y * r).mul_add_precise(-2.0 / 3.0, 5.0 / 3.0);
                let y = if SUBNORMALS { subnormal.select(y * $inv_scale, y) } else { y };
                let ordinary = abs.simd_ne(0.0) & abs.is_finite();
                // Select magnitudes first, then restore the sign. Selecting
                // between signed results can produce a wrong masked ternary
                // logic instruction on the pinned AVX-512 toolchain.
                ordinary.select(y, abs).copysign(value)
            }
        }
    };
}

cbrt!(single, f32, u32, 23, 1, 127, 128, 2, 16777216.0, 0.00390625;
    0.92807984, 0.81504166, 0.73603648, 0.65004617, 0.58375800, 0.51406258,
);
cbrt!(double, f64, u64, 52, 2, 1023, 512, 3, 18014398509481984.0, 0.000003814697265625;
    9.6415888336127797e-01, 9.0094911572942737e-01, 8.5170349905127118e-01,
    8.1176352967517162e-01, 7.6525341285608861e-01, 7.1508378703935604e-01,
    6.7599751517949214e-01, 6.4429714047789299e-01, 6.0738203629500487e-01,
    5.6756237789583885e-01, 5.3653958336190732e-01, 5.1137897928735510e-01,
);
