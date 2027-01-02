//! Hypotenuse with power-of-two rescaling to keep the squares representable.

macro_rules! hypot {
    ($mod:ident, $float:ty, $bits:ty, $shift:literal, $bias:literal) => {
        /// Hypotenuse kernels for this floating-point width.
        pub mod $mod {
            const BIAS: $bits = $bias;
            const MIN_SQUARE: $bits = BIAS / 2 + $shift;
            const MAX_SQUARE: $bits = BIAS + BIAS / 2 - 1;

            /// Euclidean norm of a pair. Infinity takes precedence over NaN.
            #[inline]
            pub fn hypot(a: $float, b: $float) -> $float {
                let a = a.abs();
                let b = b.abs();
                if a.is_infinite() || b.is_infinite() {
                    return <$float>::INFINITY;
                }
                let bits_a = a.to_bits();
                let bits_b = b.to_bits();
                let ea = bits_a >> $shift;
                let eb = bits_b >> $shift;
                let hi = ea.max(eb);
                let lo = if bits_a == 0 || bits_b == 0 {
                    hi
                } else {
                    ea.min(eb)
                };
                // Keep the biased scaling exponent nonnegative throughout.
                let scale = (BIAS + MIN_SQUARE.saturating_sub(lo)).min(BIAS + MAX_SQUARE - hi);
                let up = <$float>::from_bits(scale << $shift);
                let down = <$float>::from_bits((2 * BIAS - scale) << $shift);
                let a = a * up;
                let b = b * up;
                a.mul_add(a, b * b).sqrt() * down
            }

            /// Lane-wise Euclidean norm, using the same safe scaling as the scalar path.
            #[inline(always)]
            pub fn vector_hypot<S, V>(a: V, b: V) -> V
            where
                S: fearless_simd::Simd,
                V: fearless_simd::SimdFloat<S, Element = $float>,
            {
                use fearless_simd::prelude::*;
                let a = a.abs();
                let b = b.abs();
                let token = a.token();
                let bits_a = a.to_bits();
                let bits_b = b.to_bits();
                let ea = bits_a >> $shift;
                let eb = bits_b >> $shift;
                let hi = ea.max(eb);
                let lo = (bits_a.simd_eq(0) | bits_b.simd_eq(0))
                    .select(V::from_bits(hi), V::from_bits(ea.min(eb)))
                    .to_bits();
                let bits = |n| V::Bits::splat(token, n);
                let scale =
                    (bits(MIN_SQUARE).saturating_sub(lo) + BIAS).min(bits(BIAS + MAX_SQUARE) - hi);
                let up = V::from_bits(scale << $shift);
                let down = V::from_bits((bits(2 * BIAS) - scale) << $shift);
                let sa = a * up;
                let sb = b * up;
                let result = sa.mul_add_precise(sa, sb * sb).sqrt() * down;
                (a.is_infinite() | b.is_infinite())
                    .select(V::splat(token, <$float>::INFINITY), result)
            }
        }
    };
}

hypot!(single, f32, u32, 23, 127);
hypot!(double, f64, u64, 52, 1023);
