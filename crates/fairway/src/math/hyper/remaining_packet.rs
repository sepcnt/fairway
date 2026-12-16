// SIMD inverse and exponential hyperbolic functions share a single log or
// exponential evaluation per kernel, as in the pinned reference.
macro_rules! hyper_packets {
    ($m:ident, $t:ident) => {
        #[inline(always)]
        fn exp_hyper<S, V, const COSH: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let y = crate::math::exp::$m::vector_expm1::<S, V>(x.abs());
            let sine = (y + 2.0) / (y + 1.0) * (y * 0.5);
            let result = if COSH { (y - sine) + 1.0 } else { sine };
            let result = y.is_infinite().select(y, result);
            if COSH { result } else { result.copysign(x) }
        }

        /// Lane-wise hyperbolic sine, including signed zero.
        #[inline(always)]
        pub fn vector_sinh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            exp_hyper::<S, V, false>(x)
        }

        /// Lane-wise hyperbolic cosine.
        #[inline(always)]
        pub fn vector_cosh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            exp_hyper::<S, V, true>(x)
        }

        #[inline(always)]
        fn inverse_hyper<S, V, const COSH: bool>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            use fearless_simd::prelude::*;
            let token = x.token();
            let one = V::splat(token, 1.0);
            let a = if COSH { x } else { x.abs() };
            let big = a.simd_gt(268_435_456.0);
            let near = if COSH { a.simd_le(2.0) } else { a.simd_lt(2.0) };
            let limited = big.select(one, a);
            let (near_x, far_x) = if COSH {
                let d = limited - 1.0;
                let p = d + d.mul_add_precise(2.0, d * d).sqrt();
                let q = limited.mul_add_precise(
                    2.0, -(limited.mul_add_precise(limited, -1.0).sqrt() + limited).recip(),
                );
                (p, q)
            } else {
                let square = limited * limited;
                let root = (square + 1.0).sqrt();
                let p = limited + square / (root + 1.0);
                let q = limited.mul_add_precise(2.0, (root + limited).recip());
                (p, q)
            };
            let y = near.select(near_x + 1.0, big.select(a, far_x));
            let log = crate::math::log::$m::vector_log::<S, V, false, 0, false>(y);
            let pole = y.simd_eq(one);
            let divisor = pole.select(one, y - 1.0);
            let corrected = pole.select(near_x, log * (near_x / divisor));
            let result = near.select(corrected, log);
            let result = big.select(result + core::$t::consts::LN_2, result);
            if COSH { result } else {
                a.simd_lt(1.0 / 268_435_456.0).select(x, result.copysign(x))
            }
        }

        /// Lane-wise inverse hyperbolic sine.
        #[inline(always)]
        pub fn vector_asinh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            inverse_hyper::<S, V, false>(x)
        }

        /// Lane-wise inverse hyperbolic cosine.
        #[inline(always)]
        pub fn vector_acosh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            inverse_hyper::<S, V, true>(x)
        }

        /// Lane-wise inverse hyperbolic tangent.
        #[inline(always)]
        pub fn vector_atanh<S, V>(x: V) -> V
        where
            S: fearless_simd::Simd,
            V: fearless_simd::SimdFloat<S, Element = $t>,
        {
            let a = x.abs();
            let one = V::splat(x.token(), 1.0);
            let p = (a + a) / (one - a);
            let result = crate::math::log::$m::vector_log1p::<S, V, false, true>(p) * 0.5;
            result.copysign(x)
        }
    };
}
